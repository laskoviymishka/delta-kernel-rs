use std::sync::Arc;

use rstest::rstest;
use serde_json::{Value, json};
use url::Url;

use super::MetadataPlanner;
use super::action_set::{ActionSet, ActionSource};
use crate::action_reconciliation::log_replay::ActionReconciliationProcessor;
use crate::actions::{ROW_COMMIT_VERSION_FIELD_ID, get_all_actions_schema};
use crate::arrow::array::{Array, AsArray, BooleanArray, RecordBatch, StringArray, StructArray};
use crate::arrow::buffer::NullBuffer;
use crate::arrow::compute::filter_record_batch;
use crate::checkpoint::{CheckpointInfo, SelectedCheckpointType};
use crate::engine::arrow_data::ArrowEngineData;
use crate::engine::arrow_expression::evaluate_expression::evaluate_expression;
use crate::engine::sync::SyncEngine;
use crate::log_replay::ActionsBatch;
use crate::log_segment::LogSegment;
use crate::log_segment_files::LogSegmentFiles;
use crate::parquet::arrow::ArrowWriter;
use crate::scan::StatsOptions;
use crate::table_features::TableFeature;
use crate::unit_test_utils::plans::{execute_plan, json_rows};
use crate::unit_test_utils::{MockProtocolBuilder, create_log_path_with_size, parse_json_batch};
use crate::{KernelError, KernelResult, Predicate};

fn descriptor(location: &str, ids: &[i32]) -> Value {
    json!({"fieldIds": ids, "location": location, "fileSizeInBytes": 5})
}

fn action(kind: &str, path: &str, files: Value, dv: Option<&str>) -> Value {
    let mut payload = json!({
        "path": path, "size": 10, "partitionValues": {}, "modificationTime": 0,
        "dataChange": true, "deletionTimestamp": i64::MAX, "columnFiles": files,
    });
    if files.is_null() {
        payload.as_object_mut().unwrap().remove("columnFiles");
    }
    if let Some(dv) = dv {
        payload["deletionVector"] = json!({
            "storageType": "i", "pathOrInlineDv": dv, "sizeInBytes": 1, "cardinality": 1,
        });
    }
    json!({kind: payload})
}

#[test]
fn column_file_identity_ignores_null_action_backing() -> KernelResult<()> {
    // GIVEN: a null add whose backing values contain a path and an invalid owner count.
    let row = action("add", "hidden", json!([descriptor("bad", &[7])]), None);
    let data = ArrowEngineData::try_from_engine_data(batch(&[row]))?;
    let original = data.record_batch();
    let add = original.column_by_name("add").unwrap().as_struct();
    let mut columns = original.columns().to_vec();
    columns[original.schema().index_of("add")?] = Arc::new(StructArray::new(
        add.fields().clone(),
        add.columns().to_vec(),
        Some(NullBuffer::new_null(1)),
    ));
    let input = RecordBatch::try_new(original.schema(), columns)?;
    let features = [TableFeature::from("columnUpdates-preview".to_string())];
    let protocol = MockProtocolBuilder::new()
        .with_reader_features(&features)
        .with_writer_features(&features)
        .build();
    let (field, expression) = ActionSet::live_adds().key(ActionSource::Commit, &protocol)?;

    // WHEN: the portable expression evaluates the null action without exposing hidden children.
    let key = evaluate_expression(&expression, &input, Some(field.data_type()))?;

    // THEN: no invalid descriptor is consumed and no spurious file identity is produced.
    assert!(key.as_struct().column(0).is_null(0));
    Ok(())
}

fn batch(rows: &[Value]) -> Box<dyn crate::EngineData> {
    parse_json_batch(StringArray::from_iter_values(
        rows.iter().map(Value::to_string),
    ))
}

fn live_adds(batches: &[crate::arrow::array::RecordBatch]) -> KernelResult<Vec<Value>> {
    let mut adds: Vec<_> = json_rows(batches, false)?
        .into_iter()
        .filter_map(|mut row| row.as_object_mut()?.remove("add"))
        .filter(|add| !add.is_null())
        .collect();
    adds.sort_by_cached_key(Value::to_string);
    Ok(adds)
}

fn replay(
    history: &[Vec<Value>],
    checkpoint: bool,
    feature: &str,
    prune: bool,
) -> (KernelResult<Vec<Value>>, KernelResult<Vec<Value>>) {
    let imperative = || {
        let mut processor = ActionReconciliationProcessor::new(0, None, None);
        let mut output = Vec::new();
        for (version, rows) in history.iter().enumerate().rev() {
            for row in rows {
                let selected = processor.process_actions_batch(ActionsBatch::new(
                    batch(std::slice::from_ref(row)),
                    !(checkpoint && version == 0),
                ))?;
                let mask = BooleanArray::from(selected.filtered_data.selection_vector().to_vec());
                let data =
                    ArrowEngineData::try_from_engine_data(selected.filtered_data.into_parts().0)?;
                output.push(filter_record_batch(data.record_batch(), &mask)?);
            }
        }
        live_adds(&output)
    };
    let declarative = || {
        let directory = tempfile::tempdir().unwrap();
        let root = Url::from_directory_path(directory.path()).unwrap();
        let mut files = LogSegmentFiles::default();
        for (version, rows) in history.iter().enumerate() {
            let name = if checkpoint && version == 0 {
                format!("{version:020}.checkpoint.parquet")
            } else {
                format!("{version:020}.json")
            };
            let path = directory.path().join(&name);
            if checkpoint && version == 0 {
                let data = ArrowEngineData::try_from_engine_data(batch(rows))?;
                let mut writer = ArrowWriter::try_new(
                    std::fs::File::create(&path).unwrap(),
                    data.record_batch().schema(),
                    None,
                )?;
                writer.write(data.record_batch())?;
                writer.close()?;
            } else {
                let text = rows
                    .iter()
                    .map(Value::to_string)
                    .collect::<Vec<_>>()
                    .join("\n");
                std::fs::write(&path, text).unwrap();
            }
            let file = create_log_path_with_size(
                root.join(&name).unwrap().as_str(),
                std::fs::metadata(path).unwrap().len(),
            );
            if checkpoint && version == 0 {
                files.checkpoint_parts.push(file);
            } else {
                files.ascending_commit_files.push(file);
            }
        }
        let segment = LogSegment {
            end_version: history.len() as u64 - 1,
            checkpoint_version: checkpoint.then_some(0),
            log_root: root,
            last_checkpoint_metadata: None,
            listed: files,
        };
        let features = [TableFeature::from(feature.to_string())];
        let protocol = MockProtocolBuilder::new()
            .with_reader_features(&features)
            .with_writer_features(&features)
            .build();
        let mut planner = MetadataPlanner::new(&segment, &protocol, ActionSet::live_adds(), false)
            .with_stats(StatsOptions::json_only());
        if checkpoint {
            planner = planner.with_checkpoint_info(Arc::new(CheckpointInfo {
                checkpoint_type: SelectedCheckpointType::V1,
                leaf_checkpoint_schema: get_all_actions_schema().clone(),
                sidecars: Arc::from([]),
                size_in_bytes: 0,
                last_checkpoint: Box::new(
                    serde_json::from_value(json!({
                        "version": 0, "size": history[0].len(),
                    }))
                    .unwrap(),
                ),
            }));
        }
        if prune {
            planner = planner.with_stats_filter(Some(Predicate::FALSE));
        }
        live_adds(&execute_plan(
            &SyncEngine::new(),
            planner.replay()?.build()?,
        )?)
    };
    (imperative(), declarative())
}

#[rstest]
fn column_file_identity_replay_parity(
    #[values(false, true)] checkpoint: bool,
    #[values(false, true)] add_first: bool,
    #[values(false, true)] change_dv: bool,
    #[values("columnUpdates-preview", "columnUpdates")] feature: &str,
    #[values(Value::Null, json!([]))] no_files: Value,
) -> KernelResult<()> {
    // GIVEN: identical histories with column replacements, DV updates, and legacy file actions.
    let files = |location| {
        json!([
            descriptor("unrelated", &[7]),
            descriptor(location, &[ROW_COMMIT_VERSION_FIELD_ID]),
        ])
    };
    let old = action("add", "base", files("cf1"), Some("old-dv"));
    let mut replacement = vec![
        action("remove", "base", files("cf1"), Some("old-dv")),
        action("add", "base", files("cf2"), Some("old-dv")),
    ];
    if add_first {
        replacement.reverse();
    }
    let mut history = vec![
        vec![
            old,
            action("add", "removed", no_files.clone(), None),
            action("add", "untouched", no_files.clone(), None),
        ],
        replacement,
    ];
    let mut tail = vec![action("remove", "removed", no_files, None)];
    if change_dv {
        tail.extend([
            action("remove", "base", files("cf2"), Some("old-dv")),
            action("add", "base", files("cf2"), Some("new-dv")),
        ]);
    }
    history.push(tail);

    // WHEN: imperative batches and a portable plan replay the same commit/checkpoint history.
    let (imperative, declarative) = replay(&history, checkpoint, feature, false);
    let imperative = imperative?;
    let declarative = declarative?;

    // THEN: complete live payloads agree, and neither stale identity survives.
    assert_eq!(declarative, imperative);
    assert_eq!(declarative.len(), 2);
    let surviving = declarative
        .iter()
        .find(|add| add["path"] == "base")
        .unwrap();
    assert_eq!(surviving["columnFiles"][1]["location"], "cf2");
    assert_eq!(
        surviving["deletionVector"]["pathOrInlineDv"],
        if change_dv { "new-dv" } else { "old-dv" }
    );
    Ok(())
}

#[rstest]
#[case::add(false, false)]
#[case::removed_add(false, true)]
#[case::remove(true, true)]
fn column_file_identity_malformed_replay_parity(
    #[case] malformed_remove: bool,
    #[case] removed: bool,
    #[values(false, true)] checkpoint: bool,
    #[values(false, true)] two_owners: bool,
    #[values(false, true)] prune: bool,
) {
    // GIVEN: a malformed file action that replay or stats pruning could discard.
    let files = if two_owners {
        json!([
            descriptor("a", &[ROW_COMMIT_VERSION_FIELD_ID]),
            descriptor("b", &[ROW_COMMIT_VERSION_FIELD_ID])
        ])
    } else {
        json!([descriptor("a", &[7])])
    };
    let valid = json!([descriptor("a", &[ROW_COMMIT_VERSION_FIELD_ID])]);
    let original = if malformed_remove {
        valid.clone()
    } else {
        files.clone()
    };
    let mut history = vec![vec![action("add", "bad", original, None)]];
    if removed {
        let removal = if malformed_remove { files } else { valid };
        history.push(vec![action("remove", "bad", removal, None)]);
    }

    // WHEN: both replay implementations process the malformed history.
    let (imperative, declarative) = replay(&history, checkpoint, "columnUpdates-preview", prune);

    // THEN: validation precedes reconciliation/pruning and preserves the precise error class.
    for error in [imperative.unwrap_err(), declarative.unwrap_err()] {
        assert!(matches!(
            error.without_backtrace(),
            KernelError::InvalidStructData(_)
        ));
        assert!(
            error.to_string().contains(
                "columnFiles must have exactly one descriptor owning field id 2147483539"
            )
        );
    }
}
