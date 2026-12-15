use std::sync::Arc;

use rstest::rstest;
use serde_json::json;
use url::Url;

use super::visitors::{AddVisitor, RemoveVisitor};
use super::{
    ADD_NAME, Add, ColumnFileDescriptor, LOG_ADD_SCHEMA, REMOVE_NAME, ROW_COMMIT_VERSION_FIELD_ID,
    Remove, get_all_actions_schema,
};
use crate::arrow::array::StringArray;
use crate::engine::arrow_data::ArrowEngineData;
use crate::engine::sync::SyncEngine;
use crate::engine::sync::json::SyncJsonHandler;
use crate::object_store::ObjectStoreExt as _;
use crate::object_store::memory::InMemory;
use crate::object_store::path::Path;
use crate::parquet::arrow::ArrowWriter;
use crate::schema::{DataType, StructField, StructType, ToSchema as _, schema};
use crate::unit_test_utils::{assert_result_error_with_message, string_array_to_engine_data};
use crate::{Engine as _, FileMeta, JsonHandler as _, KernelError, Result, RowVisitor as _};

#[rstest]
#[case::absent(None)]
#[case::null(Some(serde_json::Value::Null))]
#[case::empty(Some(json!([])))]
#[case::single(Some(json!([
    {"fieldIds":[7,8,ROW_COMMIT_VERSION_FIELD_ID],
        "location":"column-1.parquet","fileSizeInBytes":123}
])))]
#[case::multiple(Some(json!([
    {"fieldIds":[8],"location":"column-1.parquet","fileSizeInBytes":123},
    {"fieldIds":[7,ROW_COMMIT_VERSION_FIELD_ID],"location":"column-2.parquet","fileSizeInBytes":456}
])))]
#[case::encoded_location(Some(json!([
    {"fieldIds":[1],"location":"columns/a%20b.parquet","fileSizeInBytes":789}
])))]
fn column_file_actions_round_trip(
    #[case] files: Option<serde_json::Value>,
    #[values(false, true)] parquet: bool,
    #[values(false, true)] commit_version: bool,
) -> Result<()> {
    // GIVEN: RFC descriptor shapes with DBR wire names, sizes, and neighboring action metadata.
    let mut add = json!({
        "path":"base.parquet", "partitionValues":{}, "size":200, "modificationTime":100,
        "dataChange":true, "baseRowId":31, "defaultRowCommitVersion":32,
        "clusteringProvider":"liquid"
    });
    let mut remove = json!({
        "path":"base.parquet", "dataChange":true, "baseRowId":41,
        "defaultRowCommitVersion":42
    });
    for action in [&mut add, &mut remove] {
        if let Some(files) = &files {
            action["columnFiles"] = files.clone();
        }
        if commit_version {
            action["fileCommitVersion"] = json!(17);
        }
        #[cfg(feature = "adaptive-metadata-in-dev")]
        {
            action["backReference"] = json!({"manifest":"manifest.parquet", "pos":9});
        }
    }
    let schema = if parquet && files.is_none() && !commit_version {
        let mut add_schema = Add::to_schema();
        let mut remove_schema = Remove::to_schema();
        for fields in [&mut add_schema, &mut remove_schema] {
            fields.field_map_mut().shift_remove("columnFiles");
            fields.field_map_mut().shift_remove("fileCommitVersion");
        }
        Arc::new(schema! { nullable "add": (add_schema), nullable "remove": (remove_schema) })
    } else {
        get_all_actions_schema().project(&[ADD_NAME, REMOVE_NAME])?
    };
    let lines = StringArray::from(vec![
        json!({"add":add}).to_string(),
        json!({"remove":remove}).to_string(),
    ]);
    let data = SyncJsonHandler::new(None).parse_json(string_array_to_engine_data(lines), schema)?;
    let mut adds = AddVisitor::default();
    let mut removes = RemoveVisitor::default();

    // WHEN: the same action visitors read JSON or a physical checkpoint with its own schema.
    if parquet {
        let batch = ArrowEngineData::try_from_engine_data(data)?;
        let mut bytes = Vec::new();
        let mut writer = ArrowWriter::try_new(&mut bytes, batch.record_batch().schema(), None)
            .map_err(KernelError::from)?;
        writer
            .write(batch.record_batch())
            .map_err(KernelError::from)?;
        writer.close().map_err(KernelError::from)?;
        let store = Arc::new(InMemory::new());
        let size = bytes.len() as u64;
        futures::executor::block_on(store.put(&Path::from("checkpoint.parquet"), bytes.into()))
            .map_err(KernelError::from)?;
        let engine = SyncEngine::new_with_store(store);
        let file = FileMeta::new(
            Url::parse("memory:///checkpoint.parquet").map_err(KernelError::from)?,
            0,
            size,
        );
        for batch in engine.parquet_handler().read_parquet_files(
            &[file],
            get_all_actions_schema().project(&[ADD_NAME, REMOVE_NAME])?,
            None,
        )? {
            let batch = batch?;
            adds.visit_rows_of(batch.as_ref())?;
            removes.visit_rows_of(batch.as_ref())?;
        }
    } else {
        adds.visit_rows_of(data.as_ref())?;
        removes.visit_rows_of(data.as_ref())?;
    }

    // THEN: absent/null fields stay absent and both visitor layouts preserve all parsed values.
    assert_eq!(adds.adds.len(), 1);
    assert_eq!(removes.removes.len(), 1);
    let parsed_add = &adds.adds[0];
    let parsed_remove = &removes.removes[0];
    let expected: Option<Vec<ColumnFileDescriptor>> = files
        .map(serde_json::from_value)
        .transpose()
        .map_err(KernelError::from)?
        .flatten();
    assert_eq!(parsed_add.column_files, expected);
    assert_eq!(parsed_remove.column_files, expected);
    assert_eq!(parsed_add.file_commit_version, commit_version.then_some(17));
    assert_eq!(
        parsed_remove.file_commit_version,
        commit_version.then_some(17)
    );
    assert_eq!(parsed_add.base_row_id, Some(31));
    assert_eq!(parsed_add.default_row_commit_version, Some(32));
    assert_eq!(parsed_add.clustering_provider.as_deref(), Some("liquid"));
    assert_eq!(parsed_remove.base_row_id, Some(41));
    assert_eq!(parsed_remove.default_row_commit_version, Some(42));
    #[cfg(feature = "adaptive-metadata-in-dev")]
    {
        assert_eq!(parsed_add.back_reference.as_ref().unwrap().pos, 9);
        assert_eq!(parsed_remove.back_reference.as_ref().unwrap().pos, 9);
    }
    if let Some(expected) = expected {
        assert_eq!(
            serde_json::to_value(expected).map_err(KernelError::from)?,
            serde_json::to_value(parsed_add).map_err(KernelError::from)?["columnFiles"]
        );
    }
    Ok(())
}

#[rstest]
#[case::null_ids(json!({"fieldIds":null,"location":"c","fileSizeInBytes":1}), "fieldIds")]
#[case::null_id(json!({"fieldIds":[null],"location":"c","fileSizeInBytes":1}),
    "cannot contain nulls")]
#[case::null_location(json!({"fieldIds":[1],"location":null,"fileSizeInBytes":1}), "location")]
#[case::null_size(json!({"fieldIds":[1],"location":"c","fileSizeInBytes":null}),
    "fileSizeInBytes")]
fn column_file_required_fields(#[case] descriptor: serde_json::Value, #[case] error: &str) {
    // GIVEN: a descriptor with a missing required value in an otherwise valid add action.
    let line = json!({"add": {"path":"base", "partitionValues":{}, "size":1,
        "modificationTime":0, "dataChange":true, "columnFiles":[descriptor]}})
    .to_string();
    // WHEN: parsing and materializing through the engine's opaque visitor interface.
    let result = SyncJsonHandler::new(None)
        .parse_json(
            string_array_to_engine_data(StringArray::from(vec![line])),
            LOG_ADD_SCHEMA.clone(),
        )
        .and_then(|batch| AddVisitor::default().visit_rows_of(batch.as_ref()));
    // THEN: required descriptor members cannot silently materialize as default values.
    assert_result_error_with_message(result, error);
}

#[rstest]
#[case::empty(vec![vec![]], Some("fieldIds must not be empty"))]
#[case::duplicate(vec![vec![1,1]], Some("duplicate field id 1"))]
#[case::overlap(vec![vec![1],vec![1]], Some("duplicate field id 1"))]
#[case::nested(vec![vec![2]], Some("not a top-level column mapping id"))]
#[case::unknown(vec![vec![99]], Some("not a top-level column mapping id"))]
#[case::reserved_overlap(vec![vec![ROW_COMMIT_VERSION_FIELD_ID],vec![ROW_COMMIT_VERSION_FIELD_ID]],
    Some("duplicate field id 2147483539"))]
#[case::no_files(vec![], None)]
#[case::no_reserved(vec![vec![1,3]], None)]
#[case::reserved(vec![vec![1,3],vec![ROW_COMMIT_VERSION_FIELD_ID]], None)]
fn column_file_validation(#[case] ids: Vec<Vec<i32>>, #[case] error: Option<&str>) {
    // GIVEN: top-level struct/array owners and a nested field with its own mapping ID.
    let field = |name, data_type, id| {
        StructField::nullable(name, data_type).with_metadata([(
            "delta.columnMapping.id",
            crate::schema::MetadataValue::Number(id),
        )])
    };
    let nested = StructType::new_unchecked([field("nested", DataType::INTEGER, 2)]);
    let schema = StructType::new_unchecked([
        field("parent", nested.into(), 1),
        field(
            "array",
            crate::schema::ArrayType::new(DataType::INTEGER, true).into(),
            3,
        ),
    ]);
    let files: Vec<_> = ids
        .into_iter()
        .map(|field_ids| ColumnFileDescriptor {
            field_ids,
            location: "columns.parquet".into(),
            file_size_in_bytes: 10,
        })
        .collect();

    // WHEN: validating ownership using the logical table schema.
    let result = ColumnFileDescriptor::validate_all(&files, &schema);

    // THEN: only disjoint top-level IDs and at most one reserved owner are accepted.
    if let Some(error) = error {
        assert_result_error_with_message(result, error);
    } else {
        result.unwrap();
    }
}
