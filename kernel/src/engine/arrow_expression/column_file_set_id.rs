use std::sync::Arc;

use crate::actions::visitors::column_file_set_id;
use crate::arrow::array::{ArrayRef, AsArray, StringArray};
use crate::arrow::datatypes::DataType;
use crate::engine_data::GetData;
use crate::{KernelError, KernelResult};

pub(super) fn evaluate(input: &ArrayRef) -> KernelResult<ArrayRef> {
    let getter: &dyn GetData<'_> = match input.data_type() {
        DataType::List(_) => input.as_list::<i32>(),
        DataType::LargeList(_) => input.as_list::<i64>(),
        DataType::ListView(_) => input.as_list_view::<i32>(),
        DataType::LargeListView(_) => input.as_list_view::<i64>(),
        data_type => {
            return Err(KernelError::invalid_expression(format!(
                "COLUMN_FILE_SET_ID expects an array of descriptors, got {data_type}"
            )));
        }
    };
    let ids = (0..input.len())
        .map(|row_index| column_file_set_id(row_index, getter))
        .collect::<KernelResult<Vec<_>>>()?;
    Ok(Arc::new(StringArray::from(ids)))
}

#[cfg(test)]
mod tests {
    use rstest::rstest;
    use serde_json::{Value, json};

    use super::*;
    use crate::arrow::array::{Array, LargeListViewArray, ListArray, ListViewArray};
    use crate::arrow::buffer::NullBuffer;
    use crate::engine::arrow_expression::evaluate_expression::{
        evaluate_expression, extract_column,
    };
    use crate::engine::arrow_utils::parse_json_to_struct;
    use crate::expressions::{Expression as Expr, UnaryExpressionOp, col};
    use crate::schema::{ArrayType, DataType as KernelType, StructField, StructType};

    fn input(files: Value) -> crate::arrow::array::RecordBatch {
        let rows = StringArray::from(vec![json!({"columnFiles": files}).to_string()]);
        let descriptor = StructType::try_new([
            StructField::nullable("fieldIds", ArrayType::new(KernelType::INTEGER, true)),
            StructField::nullable("location", KernelType::STRING),
            StructField::nullable("fileSizeInBytes", KernelType::LONG),
        ])
        .unwrap();
        let schema = Arc::new(
            StructType::try_new([StructField::nullable(
                "columnFiles",
                ArrayType::new(descriptor, true),
            )])
            .unwrap(),
        );
        parse_json_to_struct(&rows, schema).unwrap().into()
    }

    #[rstest]
    #[case::null(Value::Null, None)]
    #[case::empty(json!([]), None)]
    #[case::owner_last(json!([
        {"fieldIds":[7],"location":"ignored","fileSizeInBytes":1},
        {"fieldIds":[2147483539,2147483539],"location":"owner","fileSizeInBytes":2}
    ]), Some("owner"))]
    #[case::owner_first(json!([
        {"fieldIds":[2147483539],"location":"owner","fileSizeInBytes":2},
        {"fieldIds":[7],"location":"ignored","fileSizeInBytes":1}
    ]), Some("owner"))]
    fn column_file_set_id_expression(#[case] files: Value, #[case] expected: Option<&str>) {
        // GIVEN: a nullable descriptor list with zero or one owning descriptor.
        let batch = input(files);
        let expression = Expr::unary(UnaryExpressionOp::ColumnFileSetId, col!("columnFiles"));
        assert_eq!(
            UnaryExpressionOp::ColumnFileSetId.to_string(),
            "COLUMN_FILE_SET_ID"
        );

        // WHEN: the portable unary expression is evaluated with a declared STRING result.
        let actual = evaluate_expression(&expression, &batch, Some(&KernelType::STRING)).unwrap();

        // THEN: membership determines the location; a mismatched declared result type is rejected.
        assert_eq!(
            actual.as_string::<i32>(),
            &StringArray::from(vec![expected])
        );
        assert!(evaluate_expression(&expression, &batch, Some(&KernelType::INTEGER)).is_err());
    }

    #[rstest]
    #[case::no_owner(json!([{"fieldIds":[7],"location":"a","fileSizeInBytes":1}]))]
    #[case::two_owners(json!([
        {"fieldIds":[2147483539],"location":"a","fileSizeInBytes":1},
        {"fieldIds":[2147483539],"location":"a","fileSizeInBytes":1}
    ]))]
    #[case::missing_location(json!([{"fieldIds":[2147483539],"fileSizeInBytes":1}]))]
    #[case::missing_size(json!([{"fieldIds":[2147483539],"location":"a"}]))]
    #[case::missing_ids(json!([{"location":"a","fileSizeInBytes":1}]))]
    #[case::null_element(json!([null]))]
    #[case::null_id(json!([{"fieldIds":[null],"location":"a","fileSizeInBytes":1}]))]
    #[case::malformed_non_owner(json!([
        {"fieldIds":[2147483539],"location":"a","fileSizeInBytes":1},
        {"fieldIds":[7],"location":"b"}
    ]))]
    fn column_file_set_id_rejects_malformed_descriptors(#[case] files: Value) {
        let batch = input(files);
        let expression = Expr::unary(UnaryExpressionOp::ColumnFileSetId, col!("columnFiles"));
        assert!(evaluate_expression(&expression, &batch, None).is_err());
    }

    #[test]
    fn column_file_set_id_ignores_null_list_backing_and_honors_slices() {
        // GIVEN: null, valid and empty lists after malformed backing descriptors.
        let batch = input(json!([{"fieldIds":[7],"location":"a","fileSizeInBytes":1}]));
        let list = extract_column(&batch, &["columnFiles"]).unwrap();
        let list = list.as_list::<i32>();
        let DataType::List(field) = list.data_type() else {
            unreachable!()
        };
        let null_list: ArrayRef = Arc::new(ListArray::new(
            field.clone(),
            list.offsets().clone(),
            list.values().clone(),
            Some(NullBuffer::new_null(1)),
        ));
        let empty = extract_column(&input(json!([])), &["columnFiles"]).unwrap();
        let valid = extract_column(
            &input(json!([
                {"fieldIds":[2147483539],"location":"owner","fileSizeInBytes":1}
            ])),
            &["columnFiles"],
        )
        .unwrap();
        let arrays = [
            list as &dyn Array,
            null_list.as_ref(),
            valid.as_ref(),
            empty.as_ref(),
        ];
        let combined = crate::arrow::compute::concat(&arrays).unwrap();
        let sliced = combined.slice(1, 3);
        let large =
            crate::arrow::compute::cast(&sliced, &DataType::LargeList(field.clone())).unwrap();
        let variants: [ArrayRef; 4] = [
            sliced.clone(),
            Arc::new(ListViewArray::from(sliced.as_list::<i32>().clone())),
            large.clone(),
            Arc::new(LargeListViewArray::from(large.as_list::<i64>().clone())),
        ];

        // WHEN: the slice is evaluated in every supported Arrow list representation.
        for variant in variants {
            let actual = evaluate(&variant).unwrap();

            // THEN: offsets and validity select only the visible owning descriptor.
            assert_eq!(
                actual.as_string::<i32>(),
                &StringArray::from(vec![None, Some("owner"), None])
            );
        }
        let wrong_type: ArrayRef = Arc::new(StringArray::from(vec!["wrong type"]));
        assert!(evaluate(&wrong_type).is_err());
    }
}
