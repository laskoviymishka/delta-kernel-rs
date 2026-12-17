//! Per-file ECU read plans. TODO(#4490): Stabilize after column-update reads are supported.

use std::collections::{HashMap, HashSet};
use std::sync::LazyLock;

use super::state_info::StateInfo;
use super::transform_spec::FieldTransformSpec;
use crate::actions::visitors::visit_column_files;
use crate::actions::{ColumnFileDescriptor, ROW_COMMIT_VERSION_FIELD_ID};
use crate::engine_data::{FilteredEngineData, FilteredRowVisitor, GetData, RowIndexIterator};
use crate::expressions::column_name;
use crate::schema::{
    ColumnMetadataKey, ColumnName, ColumnNamesAndTypes, DataType, MetadataValue, StructType,
};
use crate::{KernelResult, Result, SchemaRef};

/// A column file supplying selected fields of a [`super::state::ScanFile`].
///
/// Read with [`Self::physical_schema`] and stitch by base-file row position, independent of
/// batch boundaries. Only the descriptor's owned fields are valid. Apply deletion vectors after
/// stitching, and do not push predicates on covered fields into the base-file read.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct ScanColumnFile {
    descriptor: ColumnFileDescriptor,
    physical_schema: SchemaRef,
}

impl ScanColumnFile {
    /// Returns the URI-encoded location, resolved relative to the table root when not absolute.
    pub fn location(&self) -> &str {
        &self.descriptor.location
    }

    /// Returns the size of the column file in bytes.
    pub fn file_size_in_bytes(&self) -> i64 {
        self.descriptor.file_size_in_bytes
    }

    /// Returns all top-level mapping IDs owned by this file, including unprojected fields.
    pub fn field_ids(&self) -> &[i32] {
        &self.descriptor.field_ids
    }

    /// Returns the nullable physical fields needed from this file for this scan.
    ///
    /// The materialized row commit version is matched by its Parquet field ID, not its name.
    pub fn physical_schema(&self) -> &SchemaRef {
        &self.physical_schema
    }
}

#[derive(Debug, Clone, PartialEq)]
pub(super) struct ColumnFileReadPlan {
    pub(super) column_files: Vec<ScanColumnFile>,
    pub(super) base_read_schema: SchemaRef,
}

impl ColumnFileReadPlan {
    fn try_new(
        files: Vec<ColumnFileDescriptor>,
        state: &StateInfo,
        physical_field_ids: &HashMap<&str, i64>,
    ) -> Result<Self> {
        if files.is_empty() {
            return Ok(Self {
                column_files: Vec::new(),
                base_read_schema: state.physical_schema.clone(),
            });
        }
        ColumnFileDescriptor::validate_all(&files, &state.table_schema)?;
        let owners: HashMap<_, _> = files
            .iter()
            .enumerate()
            .flat_map(|(index, file)| {
                file.field_ids
                    .iter()
                    .map(move |&field_id| (i64::from(field_id), index))
            })
            .collect();
        let mut file_fields = vec![Vec::new(); files.len()];
        let mut covered = HashSet::new();
        for field in state.physical_schema.fields() {
            let Some(field_id) = physical_field_ids.get(field.name().as_str()) else {
                continue;
            };
            let Some(&owner) = owners.get(field_id) else {
                continue;
            };
            covered.insert(field.name().clone());
            let mut field = field.clone();
            field.nullable = true;
            if *field_id == i64::from(ROW_COMMIT_VERSION_FIELD_ID) {
                field.metadata.insert(
                    ColumnMetadataKey::ParquetFieldId.as_ref().into(),
                    MetadataValue::Number(*field_id),
                );
            }
            file_fields[owner].push(field);
        }
        let mut column_files = Vec::new();
        for (descriptor, fields) in files.into_iter().zip(file_fields) {
            if !fields.is_empty() {
                column_files.push(ScanColumnFile {
                    descriptor,
                    physical_schema: StructType::try_new(fields)?.into(),
                });
            }
        }
        let base_read_schema = if covered.is_empty() {
            state.physical_schema.clone()
        } else {
            state
                .physical_schema
                .share_selected_fields(|field| !covered.contains(field.name()))
                .into()
        };
        Ok(Self {
            column_files,
            base_read_schema,
        })
    }
}

pub(super) fn resolve_column_file_plans(
    scan_files: &FilteredEngineData,
    state: &StateInfo,
) -> Result<Vec<Option<ColumnFileReadPlan>>> {
    let mut visitor = ColumnFilesVisitor {
        files: vec![None; scan_files.data().len()],
    };
    visitor.visit_rows_of(scan_files)?;
    let physical_field_ids = physical_field_ids(state);
    visitor
        .files
        .into_iter()
        .map(|files| {
            files
                .map(|files| ColumnFileReadPlan::try_new(files, state, &physical_field_ids))
                .transpose()
        })
        .collect()
}

fn physical_field_ids(state: &StateInfo) -> HashMap<&str, i64> {
    let mut field_ids: HashMap<_, _> = state
        .table_schema
        .fields()
        .filter_map(|field| {
            field
                .column_mapping_id()
                .map(|field_id| (field.physical_name(state.column_mapping_mode), field_id))
        })
        .collect();
    for spec in state.transform_spec.iter().flat_map(|spec| spec.iter()) {
        if let FieldTransformSpec::GenerateRowCommitVersion { field_name } = spec {
            field_ids.insert(field_name.as_str(), i64::from(ROW_COMMIT_VERSION_FIELD_ID));
        }
    }
    field_ids
}

struct ColumnFilesVisitor {
    files: Vec<Option<Vec<ColumnFileDescriptor>>>,
}

impl FilteredRowVisitor for ColumnFilesVisitor {
    fn selected_column_names_and_types(&self) -> (&'static [ColumnName], &'static [DataType]) {
        static COLUMNS: LazyLock<ColumnNamesAndTypes> = LazyLock::new(|| {
            (
                vec![column_name!("columnFiles")],
                vec![crate::log_replay::COLUMN_FILES_TYPE.clone()],
            )
                .into()
        });
        COLUMNS.as_ref()
    }

    fn visit_filtered<'a>(
        &mut self,
        getters: &[&'a dyn GetData<'a>],
        rows: RowIndexIterator<'_>,
    ) -> KernelResult<()> {
        for row in rows {
            self.files[row] = Some(visit_column_files(row, getters[0])?.unwrap_or_default());
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::sync::Arc;

    use rstest::rstest;

    use super::*;
    use crate::arrow::array::StringArray;
    use crate::engine::sync::SyncEngine;
    use crate::log_replay::ActionsBatch;
    use crate::log_segment::CheckpointReadInfo;
    use crate::scan::log_replay::{ScanPartitionValuesOptions, ScanStatsOptions, scan_action_iter};
    use crate::scan::{PartitionValuesOptions, StatsOptions};
    use crate::schema::{MetadataColumnSpec, StructField};
    use crate::table_features::{ColumnMappingMode, TableFeature};
    use crate::unit_test_utils::{MockProtocolBuilder, MockTableConfigurationBuilder};
    use crate::{Engine, EngineData};

    fn state(mapping: ColumnMappingMode, projection: &[&str], row_tracking: bool) -> StateInfo {
        let fields = ["alpha", "beta"]
            .into_iter()
            .enumerate()
            .map(|(index, name)| {
                StructField::not_null(name, DataType::LONG).with_metadata([
                    (
                        ColumnMetadataKey::ColumnMappingId.as_ref(),
                        MetadataValue::Number(index as i64 + 1),
                    ),
                    (
                        ColumnMetadataKey::ColumnMappingPhysicalName.as_ref(),
                        MetadataValue::String(format!("physical_{name}")),
                    ),
                ])
            });
        let table_schema: SchemaRef = StructType::try_new(fields).unwrap().into();
        let config = MockTableConfigurationBuilder::new()
            .with_schema(table_schema.clone())
            .with_column_mapping(mapping)
            .with_protocol(
                MockProtocolBuilder::new()
                    .with_features(&[
                        TableFeature::ColumnMapping,
                        TableFeature::RowTracking,
                        TableFeature::DomainMetadata,
                    ])
                    .build(),
            )
            .with_properties([
                ("delta.enableRowTracking", "true"),
                (
                    "delta.rowTracking.materializedRowIdColumnName",
                    "materialized_id",
                ),
                (
                    "delta.rowTracking.materializedRowCommitVersionColumnName",
                    "materialized_version",
                ),
            ])
            .build();
        let schema =
            table_schema.share_selected_fields(|field| projection.contains(&field.name().as_str()));
        let schema = if row_tracking {
            schema
                .add_metadata_column("commit_version", MetadataColumnSpec::RowCommitVersion)
                .unwrap()
        } else {
            schema
        };
        StateInfo::try_new(
            schema.into(),
            table_schema,
            &config,
            None,
            &StatsOptions::default(),
            &PartitionValuesOptions::default(),
            (),
        )
        .unwrap()
    }

    fn descriptors(ids: Vec<Vec<i32>>) -> Vec<ColumnFileDescriptor> {
        ids.into_iter()
            .enumerate()
            .map(|(index, field_ids)| ColumnFileDescriptor {
                field_ids,
                location: format!("cf{index}"),
                file_size_in_bytes: 10 + index as i64,
            })
            .collect()
    }

    #[rstest]
    #[case::unknown(vec![vec![99, ROW_COMMIT_VERSION_FIELD_ID]], "not a top-level")]
    #[case::duplicate(vec![vec![1], vec![1, ROW_COMMIT_VERSION_FIELD_ID]], "duplicate field id")]
    #[case::empty(vec![vec![]], "must not be empty")]
    fn column_file_validation_precedes_projection(
        #[case] ids: Vec<Vec<i32>>,
        #[case] message: &str,
    ) {
        // GIVEN: a projection that does not request any malformed ownership entry.
        let state = state(ColumnMappingMode::Name, &["beta"], false);

        // WHEN: ownership is resolved against the complete table schema.
        let result =
            ColumnFileReadPlan::try_new(descriptors(ids), &state, &physical_field_ids(&state));

        // THEN: projection pruning cannot hide an invalid descriptor.
        crate::unit_test_utils::assert_result_error_with_message(result, message);
    }

    #[rstest]
    fn cached_column_files_resolve_against_receiving_scan(
        #[values(ColumnMappingMode::Id, ColumnMappingMode::Name)] mapping: ColumnMappingMode,
    ) -> Result<()> {
        // GIVEN: a metadata scan projects no covered data or row commit version.
        let engine = SyncEngine::new();
        let raw = serde_json::json!({"add": {
            "path": "base.parquet", "size": 20, "modificationTime": 0,
            "partitionValues": {}, "dataChange": true, "defaultRowCommitVersion": 12,
            "columnFiles": [
                {"fieldIds": [1], "location": "values.parquet", "fileSizeInBytes": 8},
                {"fieldIds": [2147483539], "location": "versions.parquet", "fileSizeInBytes": 4},
            ],
        }});
        let mut masked = raw.clone();
        masked["add"]["path"] = "masked.parquet".into();
        let mut combined = raw.clone();
        combined["add"]["path"] = "other.parquet".into();
        combined["add"]["columnFiles"] = serde_json::json!([
            {"fieldIds": [1, 2147483539], "location": "combined.parquet", "fileSizeInBytes": 12}
        ]);
        let actions = crate::unit_test_utils::parse_json_batch(StringArray::from(vec![
            raw.to_string(),
            masked.to_string(),
            combined.to_string(),
        ]));
        let replay = |actions: Box<dyn EngineData>, state, cached| {
            let mut checkpoint = CheckpointReadInfo::without_stats_parsed();
            if cached {
                checkpoint.checkpoint_read_schema = crate::scan::restored_add_schema().clone();
            }
            let (mut batches, _) = scan_action_iter(
                &engine,
                std::iter::once(Ok(ActionsBatch::new(actions, !cached))),
                Arc::new(state),
                checkpoint,
                ScanStatsOptions::default(),
                ScanPartitionValuesOptions::default(),
            )
            .unwrap();
            batches.next().unwrap().unwrap()
        };
        let mut cached = replay(actions, state(mapping, &["beta"], false), false);
        let (data, _) = cached.scan_files.into_parts();
        cached.scan_files = FilteredEngineData::try_new(data, vec![true, false, true])?;
        let sparse_plans =
            resolve_column_file_plans(&cached.scan_files, &state(mapping, &["alpha"], true))?;
        assert_eq!(sparse_plans.len(), 3);
        assert!(sparse_plans[1].is_none());
        assert_eq!(sparse_plans[0].as_ref().unwrap().column_files.len(), 2);
        assert_eq!(
            sparse_plans[2].as_ref().unwrap().column_files[0].location(),
            "combined.parquet"
        );
        cached.visit_scan_files((), |_, file| {
            assert!(file.column_files.is_empty());
            assert!(file.base_read_schema.field("physical_beta").is_some());
        })?;

        // WHEN: cached raw metadata is restored and reused by a different projection.
        let restored = engine
            .evaluation_handler()
            .new_expression_evaluator(
                crate::scan::scan_row_schema(),
                crate::scan::log_replay::get_scan_metadata_transform_expr(),
                crate::scan::restored_add_schema().clone().into(),
            )?
            .evaluate(cached.scan_files.apply_selection_vector()?.as_ref())?;
        let reused = replay(restored, state(mapping, &["alpha"], true), true);

        // THEN: both files are recovered, the transform remains usable, and cloned plans persist.
        let visited = reused.visit_scan_files(Vec::new(), |files, file| files.push(file))?;
        assert_eq!(visited.len(), 2);
        let file = &visited[0];
        assert_eq!(file.path, "base.parquet");
        assert_eq!(
            file.column_files
                .iter()
                .map(ScanColumnFile::location)
                .collect::<Vec<_>>(),
            ["values.parquet", "versions.parquet"]
        );
        assert_eq!(file.base_read_schema.num_fields(), 0);
        assert!(file.transform.is_some());
        assert_eq!(file.clone(), *file);
        assert_eq!(visited[1].path, "other.parquet");
        assert_eq!(visited[1].column_files.len(), 1);
        assert_eq!(visited[1].column_files[0].location(), "combined.parquet");
        assert_eq!(visited[1].base_read_schema.num_fields(), 0);
        assert!(visited[1].transform.is_some());
        let revisited = reused.visit_scan_files(Vec::new(), |files, file| files.push(file))?;
        assert!(Arc::ptr_eq(
            file.column_files[0].physical_schema(),
            revisited[0].column_files[0].physical_schema()
        ));
        Ok(())
    }

    #[rstest]
    #[case::no_files(vec![], vec!["alpha", "beta"], vec![],
        vec!["physical_alpha", "physical_beta"])]
    #[case::one_file(vec![vec![1, ROW_COMMIT_VERSION_FIELD_ID]], vec!["alpha", "beta"],
        vec![(0, vec!["physical_alpha"])], vec!["physical_beta"])]
    #[case::two_files(vec![vec![1], vec![2, ROW_COMMIT_VERSION_FIELD_ID]], vec!["alpha", "beta"],
        vec![(0, vec!["physical_alpha"]), (1, vec!["physical_beta"])], vec![])]
    #[case::narrowed(vec![vec![2, ROW_COMMIT_VERSION_FIELD_ID], vec![1]], vec!["alpha", "beta"],
        vec![(0, vec!["physical_beta"]), (1, vec!["physical_alpha"])], vec![])]
    #[case::uncovered(vec![vec![1, ROW_COMMIT_VERSION_FIELD_ID]], vec!["beta"],
        vec![], vec!["physical_beta"])]
    #[case::pruned_owner(vec![vec![2, ROW_COMMIT_VERSION_FIELD_ID], vec![1]], vec!["alpha"],
        vec![(1, vec!["physical_alpha"])], vec![])]
    fn column_file_resolution(
        #[case] ids: Vec<Vec<i32>>,
        #[case] projection: Vec<&str>,
        #[case] expected_files: Vec<(usize, Vec<&str>)>,
        #[case] mut expected_base: Vec<&str>,
        #[values(ColumnMappingMode::Id, ColumnMappingMode::Name)] mapping: ColumnMappingMode,
        #[values(false, true)] row_tracking: bool,
        #[values(false, true)] reverse: bool,
    ) -> Result<()> {
        // GIVEN: mapped fields and raw ownership, possibly narrower than a file's physical data.
        let state = state(mapping, &projection, row_tracking);
        let mut files = descriptors(ids);
        let owner = files
            .iter()
            .position(|file| file.field_ids.contains(&ROW_COMMIT_VERSION_FIELD_ID));
        let mut expected: BTreeMap<_, _> = expected_files
            .into_iter()
            .map(|(index, fields)| (format!("cf{index}"), fields))
            .collect();
        if row_tracking {
            if let Some(owner) = owner {
                expected
                    .entry(format!("cf{owner}"))
                    .or_default()
                    .push("materialized_version");
            } else {
                expected_base.push("materialized_version");
            }
        }
        if reverse {
            files.reverse();
        }

        // WHEN: the scan computes one read plan for this base file.
        let plan = ColumnFileReadPlan::try_new(files.clone(), &state, &physical_field_ids(&state))?;

        // THEN: ownership follows IDs, unused files disappear, and covered fields leave the base.
        let actual: BTreeMap<_, _> = plan
            .column_files
            .iter()
            .map(|file| {
                assert!(
                    file.physical_schema()
                        .fields()
                        .all(StructField::is_nullable)
                );
                let descriptor = files
                    .iter()
                    .find(|raw| raw.location == file.location())
                    .unwrap();
                assert_eq!(file.field_ids(), descriptor.field_ids);
                assert_eq!(file.file_size_in_bytes(), descriptor.file_size_in_bytes);
                if let Some(field) = file.physical_schema().field("materialized_version") {
                    assert_eq!(
                        field
                            .metadata()
                            .get(ColumnMetadataKey::ParquetFieldId.as_ref()),
                        Some(&MetadataValue::Number(i64::from(
                            ROW_COMMIT_VERSION_FIELD_ID
                        )))
                    );
                }
                (
                    file.location().to_string(),
                    file.physical_schema()
                        .fields()
                        .map(|field| field.name().as_str())
                        .collect::<Vec<_>>(),
                )
            })
            .collect();
        assert_eq!(actual, expected);
        assert_eq!(
            plan.base_read_schema
                .fields()
                .map(|field| field.name().as_str())
                .collect::<Vec<_>>(),
            expected_base
        );
        assert_eq!(plan.clone(), plan);
        assert!(
            Arc::ptr_eq(&state.physical_schema, &plan.base_read_schema)
                || !plan.column_files.is_empty()
        );
        Ok(())
    }
}
