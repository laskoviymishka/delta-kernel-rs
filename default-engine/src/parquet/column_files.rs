//! Positional column-file stitching. TODO(#4490): Stabilize column-update reads.

use std::collections::HashMap;
use std::sync::Arc;

use delta_kernel::arrow::array::{RecordBatch, RecordBatchOptions};
use delta_kernel::arrow::datatypes::Schema;
use delta_kernel::engine::arrow_conversion::TryIntoArrow as _;
use delta_kernel::engine::arrow_data::ArrowEngineData;
use delta_kernel::object_store::DynObjectStore;
use delta_kernel::parquet::errors::ParquetError;
use delta_kernel::schema::SchemaRef;
use delta_kernel::{EngineData, FileMeta, KernelError, KernelResult};
use futures::stream::BoxStream;
use futures::{StreamExt as _, TryStreamExt as _};

use super::read_parquet_record_batches;

pub(super) async fn read_column_files(
    store: Arc<DynObjectStore>,
    inputs: Vec<(FileMeta, SchemaRef)>,
    physical_schema: SchemaRef,
    batch_size: usize,
) -> KernelResult<BoxStream<'static, KernelResult<Box<dyn EngineData>>>> {
    let mut streams = Vec::with_capacity(inputs.len());
    for (file, schema) in inputs {
        let batches = read_parquet_record_batches(
            store.clone(),
            vec![file],
            schema.clone(),
            None,
            1,
            batch_size,
        )
        .await?;
        streams.push((batches, schema));
    }
    stitch_batches(streams, physical_schema)
}

fn stitch_batches(
    inputs: Vec<(BoxStream<'static, KernelResult<RecordBatch>>, SchemaRef)>,
    physical_schema: SchemaRef,
) -> KernelResult<BoxStream<'static, KernelResult<Box<dyn EngineData>>>> {
    if inputs.is_empty() {
        return Err(KernelError::schema(
            "Column-file reads require a base input",
        ));
    }
    let mut owners = HashMap::new();
    for (source, (_, schema)) in inputs.iter().enumerate() {
        for (column, field) in schema.fields().enumerate() {
            if owners
                .insert(field.name().clone(), (source, column))
                .is_some()
            {
                return Err(KernelError::schema(format!(
                    "Multiple column-file inputs supply field '{}'",
                    field.name(),
                )));
            }
        }
    }
    let locations: Vec<_> = physical_schema
        .fields()
        .map(|field| {
            owners.get(field.name()).copied().ok_or_else(|| {
                KernelError::schema(format!(
                    "No column-file input supplies field '{}'",
                    field.name()
                ))
            })
        })
        .collect::<KernelResult<_>>()?;
    let arrow_schema: Schema = physical_schema.as_ref().try_into_arrow()?;
    let fields: Vec<_> = arrow_schema
        .fields()
        .iter()
        .zip(&locations)
        .map(|(field, (source, _))| {
            field
                .as_ref()
                .clone()
                .with_nullable(*source != 0 || field.is_nullable())
        })
        .collect();
    let mut streams: Vec<_> = inputs.into_iter().map(|(stream, _)| stream).collect();
    let mut batches = vec![None::<RecordBatch>; streams.len()];
    Ok(async_stream::try_stream! {
        loop {
            for (stream, batch) in streams.iter_mut().zip(&mut batches) {
                if batch.is_none() {
                    loop {
                        *batch = stream.try_next().await?;
                        if batch.as_ref().is_none_or(|batch| batch.num_rows() != 0) {
                            break;
                        }
                    }
                }
            }
            if batches.iter().all(Option::is_none) {
                break;
            }
            if batches.iter().any(Option::is_none) {
                Err(ParquetError::General(
                    "Base and column files have different row counts".into(),
                ))?;
            }
            let current = batches.iter().map(|batch| {
                batch.as_ref().ok_or_else(|| KernelError::missing_data("column-file batch"))
            }).collect::<KernelResult<Vec<_>>>()?;
            let rows = current.iter().map(|batch| batch.num_rows()).min()
                .ok_or_else(|| KernelError::missing_data("base-file batch"))?;
            let columns: Vec<_> = locations.iter().map(|&(source, column)| {
                current[source].column(column).slice(0, rows)
            }).collect();
            let fields: Vec<_> = fields.iter().zip(&columns).map(|(field, column)| {
                field.clone().with_data_type(column.data_type().clone())
            }).collect();
            let schema = Arc::new(Schema::new_with_metadata(
                fields, arrow_schema.metadata().clone(),
            ));
            let output = RecordBatch::try_new_with_options(
                schema, columns,
                &RecordBatchOptions::new().with_row_count(Some(rows)),
            )?;
            for batch in &mut batches {
                if let Some(current) = batch.take() {
                    let remaining = current.num_rows() - rows;
                    if remaining != 0 {
                        *batch = Some(current.slice(rows, remaining));
                    }
                }
            }
            yield Box::new(ArrowEngineData::new(output)) as Box<dyn EngineData>;
        }
    }
    .boxed())
}

#[cfg(test)]
mod tests {
    use std::num::NonZero;

    use delta_kernel::ParquetHandler;
    use delta_kernel::arrow::array::{Array, AsArray as _, Int64Array, ListArray, StructArray};
    use delta_kernel::arrow::datatypes::{Field, Int64Type};
    use delta_kernel::engine::arrow_conversion::TryIntoKernel as _;
    use delta_kernel::object_store::memory::InMemory;
    use delta_kernel::schema::{
        ColumnMetadataKey, DataType, MetadataColumnSpec, MetadataValue, StructField, StructType,
        schema_ref,
    };
    use delta_kernel_default_engine_test_utils::into_record_batch;
    use rstest::rstest;
    use url::Url;

    use super::*;
    use crate::executor::tokio::TokioBackgroundExecutor;
    use crate::parquet::DefaultParquetHandler;

    fn handler(batch_size: usize) -> DefaultParquetHandler<TokioBackgroundExecutor> {
        DefaultParquetHandler::new(
            Arc::new(InMemory::new()),
            Arc::new(TokioBackgroundExecutor::new()),
        )
        .with_batch_size(NonZero::new(batch_size).unwrap())
    }

    fn long_batch(names: &[&str], rows: usize, offset: i64) -> RecordBatch {
        let columns: Vec<_> = names
            .iter()
            .map(|_| {
                Arc::new(Int64Array::from_iter_values(
                    (0..rows).map(|row| offset + row as i64),
                )) as delta_kernel::arrow::array::ArrayRef
            })
            .collect();
        let fields: Vec<_> = names
            .iter()
            .map(|name| Field::new(*name, delta_kernel::arrow::datatypes::DataType::Int64, true))
            .collect();
        RecordBatch::try_new(Arc::new(Schema::new(fields)), columns).unwrap()
    }

    fn write_input(
        handler: &dyn ParquetHandler,
        name: &str,
        batch: RecordBatch,
    ) -> (FileMeta, SchemaRef) {
        let location = Url::parse(&format!("memory:///{name}.parquet")).unwrap();
        let schema = Arc::new(batch.schema().as_ref().try_into_kernel().unwrap());
        let data: Box<dyn EngineData> = Box::new(ArrowEngineData::new(batch));
        let size = handler
            .write_parquet_file(location.clone(), Box::new(std::iter::once(Ok(data))))
            .unwrap();
        (FileMeta::new(location, 0, size), schema)
    }

    fn values(batches: &[RecordBatch], name: &str) -> Vec<Option<i64>> {
        batches
            .iter()
            .flat_map(|batch| {
                batch
                    .column_by_name(name)
                    .unwrap()
                    .as_primitive::<Int64Type>()
                    .iter()
            })
            .collect()
    }

    #[rstest]
    #[case(vec![], "base input")]
    #[case(vec![schema_ref! { nullable "other": LONG }], "No column-file input")]
    #[case(vec![schema_ref! { nullable "value": LONG }; 2], "Multiple column-file inputs")]
    fn test_column_file_invalid_ownership(#[case] schemas: Vec<SchemaRef>, #[case] message: &str) {
        // GIVEN: an incomplete or ambiguous input ownership plan.
        let inputs = schemas
            .into_iter()
            .map(|schema| (futures::stream::empty().boxed(), schema))
            .collect();

        // WHEN: the stitch is planned without opening any files.
        let result = stitch_batches(inputs, schema_ref! { nullable "value": LONG });

        // THEN: a specific schema error rejects the plan before any output is returned.
        assert!(result.is_err_and(|error| {
            matches!(error.without_backtrace(), KernelError::Schema(_))
                && error.to_string().contains(message)
        }));
    }

    #[rstest]
    fn test_column_file_reads(
        #[values(1, 2, 4)] batch_size: usize,
        #[values(false, true)] narrowed: bool,
    ) {
        // GIVEN: a base file and an update whose stale narrow field may have a newer owner.
        let handler = handler(batch_size);
        let (base, _) = write_input(&handler, "base", long_batch(&["base", "updated"], 5, 0));
        let (older, older_schema) =
            write_input(&handler, "older", long_batch(&["updated", "narrow"], 5, 10));
        let mut files = vec![(
            older,
            if narrowed {
                schema_ref! { nullable "updated": LONG }
            } else {
                older_schema
            },
        )];
        if narrowed {
            files.push(write_input(
                &handler,
                "newer",
                long_batch(&["narrow"], 5, 100),
            ));
        }

        // WHEN: only the owned columns are read, in a different output order.
        let batches: Vec<_> = handler
            .read_parquet_file_with_column_files(
                &base,
                schema_ref! { nullable "base": LONG },
                &files,
                schema_ref! { nullable "narrow": LONG, nullable "base": LONG,
                nullable "updated": LONG },
                None,
            )
            .unwrap()
            .map(|batch| into_record_batch(batch.unwrap()))
            .collect();

        // THEN: narrowed ownership wins and no rows are omitted or reordered.
        assert_eq!(
            values(&batches, "base"),
            (0..5).map(Some).collect::<Vec<_>>()
        );
        assert_eq!(
            values(&batches, "updated"),
            (10..15).map(Some).collect::<Vec<_>>()
        );
        let start = if narrowed { 100 } else { 10 };
        assert_eq!(
            values(&batches, "narrow"),
            (start..start + 5).map(Some).collect::<Vec<_>>()
        );
        assert!(batches.iter().all(|batch| batch.num_rows() <= batch_size));
    }

    #[test]
    fn test_column_file_row_version_and_base_metadata() {
        // GIVEN: a row-version column stored under a different name with its reserved field ID.
        let handler = handler(2);
        let (base, _) = write_input(&handler, "base", long_batch(&["base"], 5, 0));
        let field = |name| {
            StructField::nullable(name, DataType::LONG).with_metadata([(
                ColumnMetadataKey::ParquetFieldId.as_ref(),
                MetadataValue::Number(2147483539),
            )])
        };
        let stored_schema = Arc::new(StructType::try_new([field("stored_version")]).unwrap());
        let batch = RecordBatch::try_new(
            Arc::new(stored_schema.as_ref().try_into_arrow().unwrap()),
            vec![Arc::new(Int64Array::from(vec![
                None,
                Some(1),
                Some(2),
                None,
                Some(4),
            ]))],
        )
        .unwrap();
        let (column, _) = write_input(&handler, "column", batch);
        let base_schema = schema_ref! {
            (StructField::create_metadata_column("position", MetadataColumnSpec::RowIndex))
        };
        let column_schema = Arc::new(StructType::try_new([field("version")]).unwrap());
        let output = schema_ref! {
            nullable "version": LONG,
            (StructField::create_metadata_column("position", MetadataColumnSpec::RowIndex))
        };

        // WHEN: the read schema requests the reserved ID under another physical name.
        let batches: Vec<_> = handler
            .read_parquet_file_with_column_files(
                &base,
                base_schema,
                &[(column, column_schema)],
                output,
                None,
            )
            .unwrap()
            .map(|batch| into_record_batch(batch.unwrap()))
            .collect();

        // THEN: the row version is found by ID and base positions span the batches.
        assert_eq!(
            values(&batches, "version"),
            vec![None, Some(1), Some(2), None, Some(4)]
        );
        assert_eq!(
            values(&batches, "position"),
            (0..5).map(Some).collect::<Vec<_>>()
        );
    }

    #[test]
    fn test_column_file_nested_values_with_empty_base_projection() {
        // GIVEN: all projected values come from a nullable struct and array column file.
        let handler = handler(2);
        let (base, _) = write_input(&handler, "base", long_batch(&["unused"], 3, 0));
        let list = ListArray::from_iter_primitive::<Int64Type, _, _>([
            Some(vec![Some(1), None]),
            None,
            Some(vec![Some(3)]),
        ]);
        let structure = StructArray::from(vec![(
            Arc::new(Field::new(
                "child",
                delta_kernel::arrow::datatypes::DataType::Int64,
                true,
            )),
            Arc::new(Int64Array::from(vec![Some(1), None, Some(3)]))
                as delta_kernel::arrow::array::ArrayRef,
        )]);
        let batch = RecordBatch::try_new(
            Arc::new(Schema::new(vec![
                Field::new("list", list.data_type().clone(), true),
                Field::new("structure", structure.data_type().clone(), true),
            ])),
            vec![Arc::new(list), Arc::new(structure)],
        )
        .unwrap();
        let (column, schema) = write_input(&handler, "nested", batch.clone());
        let empty = Arc::new(StructType::try_new(Vec::<StructField>::new()).unwrap());

        // WHEN: the base reader must retain row counts without returning any columns.
        let batches: Vec<_> = handler
            .read_parquet_file_with_column_files(
                &base,
                empty,
                &[(column, schema.clone())],
                schema,
                None,
            )
            .unwrap()
            .map(|batch| into_record_batch(batch.unwrap()))
            .collect();

        // THEN: the nested values and nulls are preserved over multiple output batches.
        let actual =
            delta_kernel::arrow::compute::concat_batches(&batch.schema(), &batches).unwrap();
        assert_eq!(actual, batch);
    }

    #[rstest]
    #[case(vec![2, 3], vec![3, 1, 1], vec![2, 1, 1, 1])]
    #[case(vec![0, 5], vec![1, 0, 4], vec![1, 4])]
    #[case(vec![0], vec![], vec![])]
    fn test_column_file_rechunks(
        #[case] base_chunks: Vec<usize>,
        #[case] update_chunks: Vec<usize>,
        #[case] expected_lengths: Vec<usize>,
    ) {
        // GIVEN: independent batch boundaries, including empty batches, for equal-length files.
        let input = |name, chunks: Vec<usize>| {
            let batch = long_batch(&[name], chunks.iter().sum(), 0);
            let schema = Arc::new(batch.schema().as_ref().try_into_kernel().unwrap());
            let mut offset = 0;
            let batches = chunks
                .into_iter()
                .map(|rows| {
                    let output = Ok(batch.slice(offset, rows));
                    offset += rows;
                    output
                })
                .collect::<Vec<_>>();
            (futures::stream::iter(batches).boxed(), schema)
        };

        // WHEN: the streams are stitched without assuming matching batch lengths.
        let output = stitch_batches(
            vec![input("base", base_chunks), input("updated", update_chunks)],
            schema_ref! { nullable "updated": LONG, nullable "base": LONG },
        )
        .unwrap();
        let batches: Vec<_> = futures::executor::block_on(output.try_collect()).unwrap();
        let batches: Vec<_> = batches.into_iter().map(into_record_batch).collect();

        // THEN: each output slice is aligned and the complete row sequence is retained.
        assert_eq!(
            batches
                .iter()
                .map(RecordBatch::num_rows)
                .collect::<Vec<_>>(),
            expected_lengths
        );
        assert_eq!(values(&batches, "base"), values(&batches, "updated"));
        assert_eq!(
            values(&batches, "base"),
            (0..expected_lengths.iter().sum::<usize>())
                .map(|row| Some(row as i64))
                .collect::<Vec<_>>()
        );
    }

    #[rstest]
    #[case(0, 1)]
    #[case(5, 3)]
    #[case(3, 5)]
    fn test_column_file_unequal_row_counts(#[case] base_rows: usize, #[case] update_rows: usize) {
        // GIVEN: physically readable Parquet files with different total row counts.
        let handler = handler(2);
        let (base, schema) = write_input(&handler, "base", long_batch(&["base"], base_rows, 0));
        let update = write_input(
            &handler,
            "update",
            long_batch(&["updated"], update_rows, 10),
        );

        // WHEN: the returned iterator is consumed to completion.
        let result = handler
            .read_parquet_file_with_column_files(
                &base,
                schema,
                &[update],
                schema_ref! { nullable "base": LONG, nullable "updated": LONG },
                None,
            )
            .unwrap()
            .collect::<KernelResult<Vec<_>>>();

        // THEN: exhaustion of one file cannot silently truncate the other.
        assert!(
            result.is_err_and(|error| matches!(error.without_backtrace(), KernelError::Parquet(_)))
        );
    }

    #[test]
    fn test_column_file_cancelled_before_open() {
        let handler = handler(2);
        let (base, schema) = write_input(&handler, "base", long_batch(&["base"], 5, 0));
        let token = Arc::new(test_utils::TestCancellationToken::default());
        token.cancel();
        let result = handler.read_parquet_file_with_column_files(
            &base,
            schema.clone(),
            &[],
            schema,
            Some(token),
        );
        assert!(result.is_err_and(|error| error.to_string().contains("cancel")));
    }
}
