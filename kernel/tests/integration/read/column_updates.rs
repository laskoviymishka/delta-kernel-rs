//! Synthetic fixtures omit the ECU protocol feature to exercise execution before Scan admission.
//! TODO(#4490): Validate against DBR-written golden tables through normal feature admission.

use std::num::NonZero;

use ::test_utils::delta_kernel_default_engine::DefaultEngineBuilder;
use delta_kernel::arrow::array::StructArray;
use delta_kernel::arrow::util::display::array_value_to_string;
use delta_kernel::engine::arrow_conversion::TryIntoArrow;
use delta_kernel::engine::arrow_data::ArrowEngineData;
use delta_kernel::engine::sync::SyncEngine;
use delta_kernel::engine::{CountingEngine, DelegatingEngine};
use delta_kernel::schema::{ArrayType, ColumnMetadataKey, MetadataValue, SchemaRef, StructType};
use delta_kernel::table_features::ColumnMappingMode;
use delta_kernel::{CancellationTokenRef, EngineData};
use rstest::rstest;
use serde_json::{Value, json};
use test_utils::{TestCancellationToken, token_capturing_engine};

use super::*;

const ROWS: usize = 32;
const DELETED: [usize; 6] = [3, 4, 7, 11, 18, 29];
const ROW_COMMIT_VERSION_FIELD_ID: i32 = 2147483539;

struct ColumnUpdateFixture {
    engine: Arc<dyn Engine>,
    store: Arc<InMemory>,
    root: Url,
    schema: SchemaRef,
}

impl ColumnUpdateFixture {
    async fn new(batch_size: usize) -> Self {
        let store = Arc::new(InMemory::new());
        let engine = Arc::new(
            DefaultEngineBuilder::new(store.clone())
                .with_batch_size(NonZero::new(batch_size).unwrap())
                .build(),
        );
        let items = mapped_field("items", ArrayType::new(DataType::LONG, true).into(), 3);
        let schema = Arc::new(
            StructType::try_new([
                mapped_field("left", DataType::LONG, 1),
                mapped_field("right", StructType::try_new([items]).unwrap().into(), 2),
            ])
            .unwrap(),
        );
        Self {
            engine,
            store,
            root: Url::parse("memory:///table%20root/").unwrap(),
            schema,
        }
    }

    fn write(&self, name: &str, fields: Vec<StructField>, columns: Vec<ArrayRef>) -> Value {
        let schema = StructType::try_new(fields).unwrap();
        let arrow_schema: ArrowSchema = (&schema).try_into_arrow().unwrap();
        let batch = RecordBatch::try_new(Arc::new(arrow_schema), columns).unwrap();
        let size = self
            .engine
            .parquet_handler()
            .write_parquet_file(
                self.root.join(name).unwrap(),
                Box::new(std::iter::once(Ok(
                    Box::new(ArrowEngineData::new(batch)) as Box<dyn EngineData>
                ))),
            )
            .unwrap();
        json!({"location": name, "fileSizeInBytes": size})
    }

    fn data(&self, name: &str, offset: i64, include_right: bool, version: bool) -> Value {
        let physical = self.schema.make_physical(ColumnMappingMode::Id).unwrap();
        let mut fields = vec![physical.field("physical_left").unwrap().clone()];
        let mut columns: Vec<ArrayRef> = vec![Arc::new(Int64Array::from_iter_values(
            (0..ROWS).map(|row| offset + row as i64),
        ))];
        if include_right {
            let right = physical.field("physical_right").unwrap().clone();
            let DataType::Struct(inner) = right.data_type() else {
                unreachable!()
            };
            let arrow_inner: ArrowSchema = inner.as_ref().try_into_arrow().unwrap();
            let items = ListArray::from_iter_primitive::<Int64Type, _, _>(
                (0..ROWS).map(|row| Some(vec![Some(offset + row as i64), None])),
            );
            let ArrowDataType::List(element) = arrow_inner.field(0).data_type() else {
                unreachable!()
            };
            let items = ListArray::new(
                element.clone(),
                items.offsets().clone(),
                items.values().clone(),
                None,
            );
            columns.push(Arc::new(StructArray::new(
                arrow_inner.fields().clone(),
                vec![Arc::new(items)],
                None,
            )));
            fields.push(right);
        }
        if version {
            fields.push(
                StructField::nullable("renamed_version", DataType::LONG).with_metadata([(
                    ColumnMetadataKey::ParquetFieldId.as_ref(),
                    MetadataValue::Number(i64::from(ROW_COMMIT_VERSION_FIELD_ID)),
                )]),
            );
            columns.push(Arc::new(Int64Array::from_iter(
                (0..ROWS).map(|row| (row % 2 == 1).then_some(0)),
            )));
        }
        self.write(name, fields, columns)
    }

    async fn commit(&self, version: u64, actions: Vec<Value>) {
        add_commit(
            self.root.as_str(),
            self.store.as_ref(),
            version,
            actions
                .iter()
                .map(Value::to_string)
                .collect::<Vec<_>>()
                .join("\n"),
        )
        .await
        .unwrap();
    }

    async fn history(&self, narrowed: bool, missing_version: bool, dv: bool) -> u64 {
        let base = self.data("base%20file.parquet", 0, true, false);
        let add = json!({"path": base["location"], "size": base["fileSizeInBytes"],
            "modificationTime": 100, "partitionValues": {}, "dataChange": true,
            "baseRowId": 100, "defaultRowCommitVersion": 0,
            "stats": json!({"numRecords": ROWS}).to_string()});
        self.commit(
            0,
            vec![
                json!({"protocol": {"minReaderVersion": 3, "minWriterVersion": 7,
                "readerFeatures": ["columnMapping", "deletionVectors"],
                "writerFeatures": ["columnMapping", "deletionVectors", "rowTracking",
                    "domainMetadata"]}}),
                json!({"metaData": {"id": "column-update-scan",
                "format": {"provider": "parquet", "options": {}},
                "schemaString": serde_json::to_string(self.schema.as_ref()).unwrap(),
                "partitionColumns": [], "configuration": {
                    "delta.columnMapping.mode": "id", "delta.columnMapping.maxColumnId": "3",
                    "delta.enableDeletionVectors": "true", "delta.enableRowTracking": "true",
                    "delta.rowTracking.materializedRowIdColumnName": "base_id",
                    "delta.rowTracking.materializedRowCommitVersionColumnName": "base_version"}}}),
                json!({"add": add}),
            ],
        )
        .await;
        let mut wide = self.data("wide.parquet", 100, narrowed, !missing_version);
        wide["location"] = json!(self.root.join("wide.parquet").unwrap().as_str());
        wide["fieldIds"] = if narrowed {
            json!([1, 2, ROW_COMMIT_VERSION_FIELD_ID])
        } else {
            json!([1, ROW_COMMIT_VERSION_FIELD_ID])
        };
        let mut updated = add.clone();
        updated["columnFiles"] = json!([wide]);
        updated["defaultRowCommitVersion"] = json!(1);
        if dv {
            updated["deletionVector"] = json!({"storageType": "i",
                "pathOrInlineDv": "^Bg9^0rr910000000000iXQKl0rr91000f55c8Xg0@@D72lkbi5=-{L",
                "sizeInBytes": 44, "cardinality": DELETED.len()});
        }
        self.commit(
            1,
            vec![
                json!({"remove": {"path": add["path"], "dataChange": true}}),
                json!({"add": updated}),
            ],
        )
        .await;
        if !narrowed {
            return 1;
        }
        let mut narrow = self.data("narrow%20file.parquet", 200, false, !missing_version);
        narrow["fieldIds"] = json!([1, ROW_COMMIT_VERSION_FIELD_ID]);
        let mut final_add = updated.clone();
        final_add["columnFiles"][0]["fieldIds"] = json!([2]);
        final_add["columnFiles"]
            .as_array_mut()
            .unwrap()
            .push(narrow);
        final_add["defaultRowCommitVersion"] = json!(2);
        let mut remove = updated;
        remove.as_object_mut().unwrap().remove("size");
        self.commit(
            2,
            vec![json!({"remove": remove}), json!({"add": final_add})],
        )
        .await;
        2
    }

    fn scan(&self, version: u64, tracking: bool, projection: Option<&str>) -> Scan {
        let snapshot = Snapshot::builder_for(self.root.clone())
            .at_version(version)
            .build(self.engine.as_ref())
            .unwrap();
        let mut schema = if let Some(name) = projection {
            StructType::try_new([self.schema.field(name).unwrap().clone()]).unwrap()
        } else {
            self.schema.as_ref().clone()
        };
        if tracking {
            schema = schema
                .add_metadata_column("version", MetadataColumnSpec::RowCommitVersion)
                .unwrap()
                .add_metadata_column("id", MetadataColumnSpec::RowId)
                .unwrap();
        }
        let builder = snapshot.scan_builder().with_schema(Arc::new(schema));
        let builder = if projection == Some("right") {
            builder
        } else {
            let threshold = if version == 0 { -1i64 } else { 50i64 };
            builder.with_predicate(Arc::new(Pred::gt(col!("left"), lit(threshold))))
        };
        builder.build().unwrap()
    }
}

fn mapped_field(name: &str, data_type: DataType, field_id: i64) -> StructField {
    StructField::nullable(name, data_type).with_metadata([
        (
            ColumnMetadataKey::ColumnMappingId.as_ref(),
            MetadataValue::Number(field_id),
        ),
        (
            ColumnMetadataKey::ColumnMappingPhysicalName.as_ref(),
            MetadataValue::String(format!("physical_{name}")),
        ),
    ])
}

fn scan_rows(scan: &Scan, engine: Arc<dyn Engine>) -> Vec<Vec<String>> {
    scan.execute(engine)
        .unwrap()
        .flat_map(|batch| {
            let batch: RecordBatch = ArrowEngineData::try_from_engine_data(batch.unwrap())
                .unwrap()
                .into();
            (0..batch.num_rows())
                .map(|row| {
                    (0..batch.num_columns())
                        .map(|column| array_value_to_string(batch.column(column), row).unwrap())
                        .collect::<Vec<_>>()
                })
                .collect::<Vec<_>>()
        })
        .collect()
}

#[rstest]
#[tokio::test]
async fn column_update_scan_values_dv_tracking_and_time_travel(
    #[values(false, true)] narrowed: bool,
    #[values(false, true)] missing_version: bool,
    #[values(false, true)] dv: bool,
    #[values(false, true)] tracking: bool,
    #[values(2, 7)] batch_size: usize,
) {
    // GIVEN: real Parquet inputs and log history, not DBR golden output.
    let fixture = ColumnUpdateFixture::new(batch_size).await;
    let latest = fixture.history(narrowed, missing_version, dv).await;
    for version in 0..=latest {
        let scan = fixture.scan(version, tracking, None);
        // WHEN: the actual metered default engine executes the synthetic fixture scan.
        let actual = scan_rows(&scan, fixture.engine.clone());
        // THEN: DV positions and row identities use the base, while values use their owners.
        let expected: Vec<_> = (0..ROWS)
            .filter(|row| !(dv && version > 0 && DELETED.contains(row)))
            .map(|row| {
                let left = row as i64 + 100 * version as i64;
                let right = row as i64 + if narrowed && version > 0 { 100 } else { 0 };
                let mut values = vec![left.to_string(), format!("{{items: [{right}, ]}}")];
                if tracking {
                    values.push(if version == 0 || (!missing_version && row % 2 == 1) {
                        "0".into()
                    } else {
                        version.to_string()
                    });
                    values.push((100 + row).to_string());
                }
                values
            })
            .collect();
        assert_eq!(actual, expected, "snapshot version {version}");
    }
}

#[tokio::test]
async fn column_update_scan_empty_base_projection_and_unsupported_handler() {
    // GIVEN: a projection owned entirely by a column file and a real default-engine fixture.
    let fixture = ColumnUpdateFixture::new(3).await;
    fixture.history(false, false, false).await;
    let scan = fixture.scan(1, false, Some("left"));
    // WHEN: all requested data comes from the update file.
    let rows: usize = scan
        .execute(fixture.engine.clone())
        .unwrap()
        .map(|batch| batch.unwrap().len())
        .sum();
    // THEN: zero-column base batches still contribute row counts and no predicates are pushed.
    assert_eq!(rows, ROWS);
    let unsupported = Arc::new(
        DelegatingEngine::new(fixture.engine.clone())
            .with_parquet_handler(SyncEngine::new().parquet_handler()),
    );
    let errors = scan.execute(unsupported).unwrap().collect::<Vec<_>>();
    assert!(
        errors[0]
            .as_ref()
            .err()
            .unwrap()
            .to_string()
            .contains("column-file reads")
    );
}

#[tokio::test]
async fn column_update_scan_uncovered_projection_uses_base_reader() {
    // GIVEN: an update covering only left, and a scan requesting the untouched struct.
    let fixture = ColumnUpdateFixture::new(7).await;
    fixture.history(false, false, false).await;
    let scan = fixture.scan(1, false, Some("right"));
    fixture
        .store
        .delete(&Path::from_url_path(fixture.root.join("wide.parquet").unwrap().path()).unwrap())
        .await
        .unwrap();
    // WHEN: the projection-pruned plan executes with its unneeded update file absent.
    let rows: usize = scan
        .execute(fixture.engine.clone())
        .unwrap()
        .map(|batch| batch.unwrap().len())
        .sum();
    // THEN: the ordinary reader succeeds without accessing the column file.
    assert_eq!(rows, ROWS);
}

#[cfg(feature = "declarative-plans")]
#[tokio::test]
async fn column_update_scan_plan_handler_uses_real_fallback() {
    // GIVEN: a real engine wrapped by the plan-based handler's existing fallback surface.
    let fixture = ColumnUpdateFixture::new(7).await;
    fixture.history(true, false, true).await;
    let handler = delta_kernel::engine::plans::parquet::PlanBasedParquetHandler::new(
        Arc::new(delta_kernel::engine::sync::plan::SyncPlanExecutor::default()),
        Some(fixture.engine.parquet_handler()),
    );
    let engine = Arc::new(
        DelegatingEngine::new(fixture.engine.clone()).with_parquet_handler(Arc::new(handler)),
    );
    let scan = fixture.scan(2, true, None);
    // WHEN: the same scan is executed with and without the plan-based adapter.
    let expected = scan_rows(&scan, fixture.engine.clone());
    let actual = scan_rows(&scan, engine);
    // THEN: the fallback preserves stitched values, DV positions, and row metadata.
    assert_eq!(actual, expected);
}

#[tokio::test]
async fn column_update_scan_advertised_feature_stays_rejected() {
    // GIVEN: a synthetic history that explicitly advertises the ECU preview reader feature.
    let fixture = ColumnUpdateFixture::new(7).await;
    fixture.history(false, false, false).await;
    fixture
        .commit(
            2,
            vec![
                json!({"protocol": {"minReaderVersion": 3, "minWriterVersion": 7,
            "readerFeatures": ["columnMapping", "deletionVectors", "columnUpdates-preview"],
            "writerFeatures": ["columnMapping", "deletionVectors", "rowTracking",
                "domainMetadata", "columnUpdates-preview"]}}),
            ],
        )
        .await;
    // WHEN: normal admission is used rather than the fixture-only protocol omission.
    let result = Snapshot::builder_for(fixture.root.clone())
        .build(fixture.engine.as_ref())
        .and_then(|snapshot| snapshot.scan_builder().build());
    // THEN: PR6b does not enable production ECU scans.
    assert!(
        result
            .err()
            .unwrap()
            .to_string()
            .contains("columnUpdates-preview")
    );
}

#[rstest]
#[tokio::test]
async fn column_update_scan_wrappers_preserve_counts_and_cancellation(
    #[values(false, true)] cancelled: bool,
) {
    // GIVEN: a real stitched scan through counting and token-recording decorators.
    let fixture = ColumnUpdateFixture::new(7).await;
    fixture.history(true, false, false).await;
    let counted = Arc::new(CountingEngine::new(fixture.engine.clone()));
    let (engine, captured) = token_capturing_engine(counted.clone());
    let token: CancellationTokenRef = Arc::new(if cancelled {
        TestCancellationToken::cancelled()
    } else {
        TestCancellationToken::default()
    });
    let snapshot = Snapshot::builder_for(fixture.root.clone())
        .build(fixture.engine.as_ref())
        .unwrap();
    let scan = snapshot
        .scan_builder()
        .with_cancellation_token(token.clone())
        .build()
        .unwrap();
    // WHEN: the cancellation-scoped scan is consumed through the decorated engine.
    let result = scan.execute(Arc::new(engine)).and_then(|batches| {
        batches
            .map(|batch| batch.map(|batch| batch.len()))
            .sum::<delta_kernel::Result<usize>>()
    });
    // THEN: an uncancelled read is counted once and retains the supplied token identity.
    if cancelled {
        assert!(matches!(
            result,
            Err(delta_kernel::Error::Kernel(
                delta_kernel::KernelError::Cancelled
            ))
        ));
    } else {
        assert_eq!(result.unwrap(), ROWS);
        assert_eq!(counted.parquet.op_count(), 1);
        assert!(Arc::ptr_eq(&captured.parquet_token().unwrap(), &token));
    }
}
