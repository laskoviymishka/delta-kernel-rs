use rstest::rstest;

use super::*;
use crate::unit_test_utils::column_update_batch;

#[rstest]
fn column_file_identity_deduplicates_same_set(
    #[values(false, true)] with_dv: bool,
) -> KernelResult<()> {
    // GIVEN: repeated adds with the same owner location but different descriptor order.
    let mut seen = HashSet::new();
    let mut live_adds = HashSet::new();
    let mut removes = HashSet::new();

    // WHEN: replay sees both representations across batches.
    for owner_first in [false, true] {
        let batch = column_update_batch(&[("add", Some("cf"))], owner_first, with_dv);
        let result = process_batch(
            batch,
            &AddSkipping::KeepAll,
            &mut seen,
            &mut live_adds,
            &mut removes,
            None,
        )?;

        // THEN: descriptor order does not create a second identity.
        assert_eq!(result.is_some(), !owner_first);
    }
    assert_eq!(live_adds.len(), 1);
    assert_eq!(
        live_adds.iter().next().unwrap().column_file_set_id(),
        Some("cf")
    );
    assert!(removes.is_empty());
    Ok(())
}

#[rstest]
fn column_file_identity_keeps_incremental_add(
    #[values(false, true)] split_batches: bool,
    #[values(false, true)] add_first: bool,
    #[values(None, Some("old-cf"))] old_set_id: Option<&str>,
    #[values(false, true)] owner_first: bool,
    #[values(false, true)] with_dv: bool,
) -> KernelResult<()> {
    // GIVEN: an ECU replacement retains its base path and DV.
    let mut rows = [("remove", old_set_id), ("add", Some("new-cf"))];
    if add_first {
        rows.reverse();
    }
    let batches: Vec<_> = if split_batches {
        rows.chunks(1).collect()
    } else {
        vec![&rows[..]]
    };
    let mut seen = HashSet::new();
    let mut live_adds = HashSet::new();
    let mut removes = HashSet::new();
    let mut selected = 0;

    // WHEN: incremental replay consumes one commit or separate newest-first commit batches.
    for rows in batches {
        let batch = column_update_batch(rows, owner_first, with_dv);
        if let Some(result) = process_batch(
            batch,
            &AddSkipping::KeepAll,
            &mut seen,
            &mut live_adds,
            &mut removes,
            None,
        )? {
            selected += result
                .selection_vector()
                .iter()
                .filter(|keep| **keep)
                .count();
        }
    }

    // THEN: summary keys preserve both identities and the live Add remains in the stream.
    let dv_id = with_dv.then(|| "isame".to_string());
    assert_eq!(selected, 1);
    assert_eq!(
        live_adds,
        HashSet::from([FileActionKey::new(
            "base.parquet",
            dv_id.clone(),
            Some("new-cf".into()),
        )])
    );
    assert_eq!(
        removes,
        HashSet::from([FileActionKey::new(
            "base.parquet",
            dv_id,
            old_set_id.map(str::to_string),
        )])
    );
    Ok(())
}
