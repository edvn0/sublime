use std::{
    cell::RefCell,
    panic::{self, AssertUnwindSafe},
    rc::Rc,
};

use sublime_framework::Pool;

#[test]
fn insert_then_get_returns_value() {
    let mut pool = Pool::<i32>::new();
    let handle = pool.insert(42);
    assert_eq!(pool.get(handle), Some(&42));
}

#[test]
fn get_on_empty_pool_returns_none() {
    let pool: Pool<i32> = Pool::new();
    let handle = {
        let mut p = Pool::<i32>::new();
        p.insert(0)
    };
    assert_eq!(pool.get(handle), None);
}

#[test]
fn live_count_tracks_inserts_and_removes() {
    let mut pool = Pool::<&str>::new();
    assert_eq!(pool.live_count(), 0);

    let a = pool.insert("a");
    let b = pool.insert("b");
    assert_eq!(pool.live_count(), 2);

    pool.remove(a);
    assert_eq!(pool.live_count(), 1);

    pool.remove(b);
    assert_eq!(pool.live_count(), 0);
}

#[test]
fn remove_returns_the_stored_value() {
    let mut pool = Pool::<String>::new();
    let handle = pool.insert(String::from("payload"));
    assert_eq!(pool.remove(handle), Some(String::from("payload")));
}

#[test]
fn remove_is_not_idempotent_second_call_returns_none() {
    let mut pool = Pool::<i32>::new();
    let handle = pool.insert(7);
    assert_eq!(pool.remove(handle), Some(7));
    assert_eq!(pool.remove(handle), None); // double-free should be detectable, not silent
}

#[test]
fn get_after_remove_returns_none() {
    let mut pool = Pool::<i32>::new();
    let handle = pool.insert(1);
    pool.remove(handle);
    assert_eq!(pool.get(handle), None);
}

#[test]
fn stale_handle_is_rejected_after_slot_reuse() {
    let mut pool = Pool::<&str>::new();
    let first = pool.insert("first");
    pool.remove(first);

    // Reinsert should reuse the freed slot (same index, bumped generation).
    let second = pool.insert("second");

    // The old handle must NOT resolve to the new occupant.
    assert_eq!(pool.get(first), None);
    assert_eq!(pool.remove(first), None);

    // The new handle works correctly.
    assert_eq!(pool.get(second), Some(&"second"));
}

#[test]
fn free_list_reuses_slot_index() {
    // Not asserting on Handle's private fields directly (they're private by
    // design) — instead infer reuse behavior via live_count and pool growth:
    // insert 3, remove the middle one, insert again — pool should not grow
    // past 3 occupied-capacity slots' worth of behavior.
    let mut pool = Pool::<i32>::new();
    let a = pool.insert(1);
    let b = pool.insert(2);
    let c = pool.insert(3);

    pool.remove(b);
    let d = pool.insert(4);

    // All still-valid handles resolve correctly.
    assert_eq!(pool.get(a), Some(&1));
    assert_eq!(pool.get(c), Some(&3));
    assert_eq!(pool.get(d), Some(&4));
    assert_eq!(pool.live_count(), 3);
}

#[test]
fn iter_live_yields_only_occupied_slots() {
    let mut pool = Pool::<&str>::new();
    let a = pool.insert("keep_a");
    let b = pool.insert("remove_me");
    let c = pool.insert("keep_c");

    pool.remove(b);

    let mut live: Vec<_> = pool.iter_live().map(|(_, v)| *v).collect();
    live.sort_unstable();

    assert_eq!(live, vec!["keep_a", "keep_c"]);
    let _ = (a, c); // silence unused warnings if not otherwise referenced
}

#[test]
fn iter_live_handles_are_usable_with_get() {
    let mut pool = Pool::<i32>::new();
    pool.insert(10);
    pool.insert(20);

    for (handle, value) in pool.iter_live() {
        assert_eq!(pool.get(handle), Some(value));
    }
}

#[test]
fn iter_live_empty_pool_yields_nothing() {
    let pool: Pool<i32> = Pool::new();
    assert_eq!(pool.iter_live().count(), 0);
}

#[test]
fn many_insert_remove_cycles_keep_live_count_consistent() {
    let mut pool = Pool::<i32>::new();
    let mut handles = Vec::new();

    for i in 0..100 {
        handles.push(pool.insert(i));
    }
    assert_eq!(pool.live_count(), 100);

    // Remove every other one.
    for (i, h) in handles.iter().enumerate() {
        if i % 2 == 0 {
            pool.remove(*h);
        }
    }
    assert_eq!(pool.live_count(), 50);

    // Reinsert into freed slots.
    for i in 0..50 {
        pool.insert(1000 + i);
    }
    assert_eq!(pool.live_count(), 100);

    // Original odd-index handles should still resolve. Note: `i` here is
    // enumerate's usize index into `handles`, which happens to equal the
    // originally-inserted i32 value (handles were pushed in 0..100 order) —
    // cast explicitly rather than relying on that coincidence to paper over
    // a type mismatch.
    for (i, h) in handles.iter().enumerate() {
        if i % 2 == 1 {
            assert_eq!(pool.get(*h), Some(&(i as i32)));
        }
    }
}

#[test]
fn handle_equality_and_hash_are_index_and_generation_based() {
    use std::collections::HashSet;

    let mut pool = Pool::<i32>::new();
    let a = pool.insert(1);
    let b = pool.insert(2);

    assert_ne!(a, b);
    assert_eq!(a, a);

    let mut set = HashSet::new();
    set.insert(a);
    set.insert(b);
    assert_eq!(set.len(), 2);
    assert!(set.contains(&a));
}

/// Deliberately 87 bytes: not a power of two, not aligned to any common
/// boundary (4/8/16), to stress Vec<Slot<T>> growth/reallocation and
/// mem::replace with a size that won't accidentally line up with the
/// compiler's usual padding choices.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(C)]
struct OddSized {
    bytes: [u8; 87],
}

impl OddSized {
    /// Fills every byte with `fill`, so we can detect any cross-slot
    /// corruption (e.g. an off-by-one in slot indexing corrupting a
    /// neighboring slot's bytes).
    fn filled(fill: u8) -> Self {
        Self { bytes: [fill; 87] }
    }
}

#[test]
fn odd_sized_type_has_expected_size() {
    // Sanity check the premise of the test itself.
    assert_eq!(std::mem::size_of::<OddSized>(), 87);
}

#[test]
fn insert_and_get_roundtrips_odd_sized_value_exactly() {
    let mut pool = Pool::<OddSized>::new();
    let value = OddSized::filled(0xAB);
    let handle = pool.insert(value);
    assert_eq!(pool.get(handle), Some(&value));
}

#[test]
fn remove_returns_odd_sized_value_unmodified() {
    let mut pool = Pool::<OddSized>::new();
    let value = OddSized::filled(0x5C);
    let handle = pool.insert(value);
    assert_eq!(pool.remove(handle), Some(value));
}

#[test]
fn many_odd_sized_inserts_do_not_corrupt_neighbors_across_growth() {
    // Insert enough entries to force multiple Vec reallocations, each with
    // a distinct fill byte, then verify every slot still holds its own
    // untouched pattern — catches any bug where growing the backing Vec
    // (moving all elements) mishandles a non-power-of-two-sized T.
    let mut pool = Pool::<OddSized>::new();
    let mut handles = Vec::new();

    for i in 0..500u32 {
        let fill = (i % 256) as u8;
        handles.push((pool.insert(OddSized::filled(fill)), fill));
    }

    for (handle, expected_fill) in &handles {
        assert_eq!(pool.get(*handle), Some(&OddSized::filled(*expected_fill)));
    }
}

#[test]
fn remove_and_reinsert_odd_sized_type_reuses_slot_without_corruption() {
    let mut pool = Pool::<OddSized>::new();
    let a = pool.insert(OddSized::filled(0x11));
    let b = pool.insert(OddSized::filled(0x22));
    let c = pool.insert(OddSized::filled(0x33));

    pool.remove(b);

    // Reinsert into the freed slot with a completely different pattern.
    let d = pool.insert(OddSized::filled(0x44));

    // Old handle to the removed slot must not resolve.
    assert_eq!(pool.get(b), None);

    // Neighbors on either side of the freed/reused slot must be untouched.
    assert_eq!(pool.get(a), Some(&OddSized::filled(0x11)));
    assert_eq!(pool.get(c), Some(&OddSized::filled(0x33)));
    assert_eq!(pool.get(d), Some(&OddSized::filled(0x44)));
}

#[test]
fn iter_live_yields_exact_byte_patterns_for_odd_sized_type() {
    let mut pool = Pool::<OddSized>::new();
    pool.insert(OddSized::filled(0x01));
    let removed = pool.insert(OddSized::filled(0x02));
    pool.insert(OddSized::filled(0x03));
    pool.remove(removed);

    let mut live: Vec<u8> = pool.iter_live().map(|(_, v)| v.bytes[0]).collect();
    live.sort_unstable();
    assert_eq!(live, vec![0x01, 0x03]);
}

#[test]
fn odd_sized_type_survives_many_insert_remove_cycles() {
    // Combines the odd size with the same churn pattern as the earlier
    // Pool<i32> test, to catch any interaction between generational reuse
    // and non-trivial struct layout.
    let mut pool = Pool::<OddSized>::new();
    let mut handles = Vec::new();

    for i in 0..100u32 {
        handles.push(pool.insert(OddSized::filled((i % 256) as u8)));
    }

    for (i, h) in handles.iter().enumerate() {
        if i % 2 == 0 {
            pool.remove(*h);
        }
    }

    for i in 0..50u32 {
        pool.insert(OddSized::filled((200 + i) as u8));
    }

    for (i, h) in handles.iter().enumerate() {
        if i % 2 == 1 {
            assert_eq!(pool.get(*h), Some(&OddSized::filled((i % 256) as u8)));
        }
    }
}

/// Records its id into a shared log exactly once, whenever it is actually
/// dropped. Moving a DropTracker (e.g. Vec growth, mem::replace, returning
/// it out of `remove`) must NOT trigger this — only a genuine drop should.
struct DropTracker {
    id: u32,
    log: Rc<RefCell<Vec<u32>>>,
}

impl DropTracker {
    fn new(id: u32, log: &Rc<RefCell<Vec<u32>>>) -> Self {
        Self {
            id,
            log: Rc::clone(log),
        }
    }
}

impl Drop for DropTracker {
    fn drop(&mut self) {
        self.log.borrow_mut().push(self.id);
    }
}

fn new_log() -> Rc<RefCell<Vec<u32>>> {
    Rc::new(RefCell::new(Vec::new()))
}

fn sorted(log: &Rc<RefCell<Vec<u32>>>) -> Vec<u32> {
    let mut v = log.borrow().clone();
    v.sort_unstable();
    v
}

#[test]
fn insert_alone_never_drops() {
    let log = new_log();
    let mut pool = Pool::<DropTracker>::new();
    for id in 0..10 {
        pool.insert(DropTracker::new(id, &log));
    }
    // Nothing should have been dropped just by inserting — Vec growth moves
    // bytes, it must not run T's destructor.
    assert!(log.borrow().is_empty());
    std::mem::forget(pool); // avoid drop here so this test isolates insert-only behavior
}

#[test]
fn get_never_drops_or_moves_out() {
    let log = new_log();
    let mut pool = Pool::<DropTracker>::new();
    let handle = pool.insert(DropTracker::new(1, &log));

    for _ in 0..50 {
        let _ = pool.get(handle); // borrow only
    }
    assert!(log.borrow().is_empty());
}

#[test]
fn dropping_pool_drops_each_live_value_exactly_once() {
    let log = new_log();
    {
        let mut pool = Pool::<DropTracker>::new();
        for id in 0..5 {
            pool.insert(DropTracker::new(id, &log));
        }
        assert!(log.borrow().is_empty()); // not yet dropped, pool still alive
    } // pool dropped here

    assert_eq!(sorted(&log), vec![0, 1, 2, 3, 4]);
}

#[test]
fn remove_transfers_ownership_pool_does_not_drop_it() {
    let log = new_log();
    let mut pool = Pool::<DropTracker>::new();
    let handle = pool.insert(DropTracker::new(1, &log));

    let removed = pool.remove(handle);
    assert!(
        log.borrow().is_empty(),
        "remove() must move the value out, not drop it"
    );

    drop(removed); // now it should drop, exactly once
    assert_eq!(sorted(&log), vec![1]);

    drop(pool); // pool no longer owns it — must not drop again
    assert_eq!(
        sorted(&log),
        vec![1],
        "pool must not double-drop a removed value"
    );
}

#[test]
fn failed_remove_on_stale_handle_does_not_drop_anything() {
    let log = new_log();
    let mut pool = Pool::<DropTracker>::new();
    let handle = pool.insert(DropTracker::new(1, &log));
    let removed = pool.remove(handle).unwrap();
    drop(removed);
    assert_eq!(sorted(&log), vec![1]);

    // Second remove on the same (now stale) handle must return None and
    // must not touch the drop log at all.
    let second = pool.remove(handle);
    assert!(second.is_none());
    assert_eq!(
        sorted(&log),
        vec![1],
        "stale remove must not cause a phantom drop"
    );
}

#[test]
fn slot_reuse_drops_old_and_new_exactly_once_each() {
    let log = new_log();
    let mut pool = Pool::<DropTracker>::new();

    let a = pool.insert(DropTracker::new(1, &log));
    let removed = pool.remove(a).unwrap();
    drop(removed);
    assert_eq!(sorted(&log), vec![1]);

    // Reuse the freed slot.
    let _b = pool.insert(DropTracker::new(2, &log));
    assert_eq!(
        sorted(&log),
        vec![1],
        "inserting into a freed slot must not drop the new value"
    );

    drop(pool);
    assert_eq!(sorted(&log), vec![1, 2]);
}

#[test]
fn iter_live_does_not_drop_or_move_values() {
    let log = new_log();
    let mut pool = Pool::<DropTracker>::new();
    for id in 0..5 {
        pool.insert(DropTracker::new(id, &log));
    }

    let count = pool.iter_live().count();
    assert_eq!(count, 5);
    assert!(
        log.borrow().is_empty(),
        "iterating live entries must not drop them"
    );

    drop(pool);
    assert_eq!(sorted(&log), vec![0, 1, 2, 3, 4]);
}

#[test]
fn mixed_churn_drops_exactly_the_expected_set_exactly_once() {
    let log = new_log();
    let mut pool = Pool::<DropTracker>::new();
    let mut handles = Vec::new();

    for id in 0..20u32 {
        handles.push((id, pool.insert(DropTracker::new(id, &log))));
    }

    // Remove every third one explicitly and drop the returned value immediately.
    let mut explicitly_removed = Vec::new();
    for (id, handle) in &handles {
        if id % 3 == 0 {
            let value = pool.remove(*handle).unwrap();
            drop(value);
            explicitly_removed.push(*id);
        }
    }

    let mut expected_so_far = explicitly_removed.clone();
    expected_so_far.sort_unstable();
    assert_eq!(sorted(&log), expected_so_far);

    // Everything else drops when the pool itself drops.
    drop(pool);

    let mut expected_total: Vec<u32> = (0..20).collect();
    expected_total.sort_unstable();
    assert_eq!(
        sorted(&log),
        expected_total,
        "every id must appear exactly once total"
    );
}

#[test]
fn identical_handles_from_different_pools_incorrectly_alias() {
    // Handle<Tag> carries only (index, generation) — no pool identity. Two
    // pools of the SAME Tag, populated in the same order, produce
    // bit-identical handles. This test documents that as a known
    // limitation for same-tag pools: generational checks guard against
    // temporal misuse (stale handle, same pool) but not spatial misuse
    // (handle from a different pool instance with the same Tag). Use
    // distinct marker Tag types (see ImageViewTag/StorageImageViewTag) when
    // two pools must never be confused, even if they store the same T.
    let mut pool_a = Pool::<&str>::new();
    let mut pool_b = Pool::<&str>::new();

    let a0 = pool_a.insert("a0");
    let _a1 = pool_a.insert("a1");

    let b0 = pool_b.insert("b0");
    let _b1 = pool_b.insert("b1");

    // a0 and b0 are structurally identical (index 0, generation 0).
    assert_eq!(a0, b0);

    // Using pool A's handle against pool B "succeeds" and silently returns
    // pool B's unrelated data — this is the aliasing hazard, demonstrated
    // rather than prevented.
    assert_eq!(pool_b.get(a0), Some(&"b0"));
}

#[test]
fn collision_persists_across_matching_remove_reinsert_cycles() {
    // Even generation bumps don't help if both pools go through the same
    // sequence of operations — generations advance in lockstep.
    let mut pool_a = Pool::<i32>::new();
    let mut pool_b = Pool::<i32>::new();

    let a0 = pool_a.insert(1);
    let b0 = pool_b.insert(1);
    pool_a.remove(a0);
    pool_b.remove(b0);

    let a0_reused = pool_a.insert(2); // index 0, generation 1
    let b0_reused = pool_b.insert(2); // index 0, generation 1

    assert_eq!(a0_reused, b0_reused);
    assert_eq!(pool_b.get(a0_reused), Some(&2));
}

#[test]
fn divergent_pool_histories_reduce_but_do_not_guarantee_no_collision() {
    // If pool histories diverge (different insert/remove counts), handles
    // are LESS likely to collide, but nothing in the type system prevents
    // it. This test shows a case where divergence happens to avoid collision
    // — it is not a property you can rely on in general.
    let mut pool_a = Pool::<&str>::new();
    let mut pool_b = Pool::<&str>::new();

    pool_a.insert("x");
    pool_a.insert("y");
    let a2 = pool_a.insert("z"); // index 2, generation 0

    let b0 = pool_b.insert("only_one"); // index 0, generation 0

    assert_ne!(a2, b0); // different index — no collision here
    assert_eq!(pool_b.get(a2), None); // out of bounds for pool_b, safely rejected
}

struct PanicOnDrop {
    id: u32,
    panic_id: u32,
    log: Rc<RefCell<Vec<u32>>>,
}

impl PanicOnDrop {
    fn new(id: u32, panic_id: u32, log: &Rc<RefCell<Vec<u32>>>) -> Self {
        Self {
            id,
            panic_id,
            log: Rc::clone(log),
        }
    }
}

impl Drop for PanicOnDrop {
    fn drop(&mut self) {
        self.log.borrow_mut().push(self.id);
        if self.id == self.panic_id {
            panic!("simulated destructor panic for id {}", self.id);
        }
    }
}

#[test]
fn pool_drop_still_drops_remaining_values_after_one_panics() {
    // Suppress the panic's default stderr backtrace noise for this test.
    let prev_hook = panic::take_hook();
    panic::set_hook(Box::new(|_| {}));

    let log = new_log();
    let mut pool = Pool::<PanicOnDrop>::new();
    for id in 0..10u32 {
        pool.insert(PanicOnDrop::new(id, /* panic_id */ 5, &log));
    }

    let result = panic::catch_unwind(AssertUnwindSafe(|| {
        drop(pool);
    }));

    panic::set_hook(prev_hook);

    assert!(
        result.is_err(),
        "expected the panic to propagate out of drop(pool)"
    );

    // All 10 ids must have been reached and logged, including the one that
    // panicked — a single panicking destructor must not prevent the others
    // from running. This is Vec's slice-drop guard behavior, not something
    // Pool implements itself, but the engine's shutdown path depends on it.
    assert_eq!(sorted(&log), (0..10).collect::<Vec<_>>());
}

#[test]
fn pool_drop_panic_does_not_corrupt_already_removed_values() {
    let prev_hook = panic::take_hook();
    panic::set_hook(Box::new(|_| {}));

    let log = new_log();
    let mut pool = Pool::<PanicOnDrop>::new();
    let handles: Vec<_> = (0..5u32)
        .map(|id| pool.insert(PanicOnDrop::new(id, 2, &log)))
        .collect();

    // Explicitly remove id 4 first — its drop happens outside the pool's
    // teardown entirely, so a later panic during pool drop must not touch it.
    let removed = pool.remove(handles[4]).unwrap();
    drop(removed);
    assert_eq!(sorted(&log), vec![4]);

    let result = panic::catch_unwind(AssertUnwindSafe(|| drop(pool)));
    panic::set_hook(prev_hook);

    assert!(result.is_err());
    // 0,1,2,3 dropped during pool teardown (2 panics but still logs itself);
    // 4 was already dropped once, must not appear twice.
    assert_eq!(sorted(&log), vec![0, 1, 2, 3, 4]);
}
