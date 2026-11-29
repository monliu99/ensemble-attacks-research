from ensattack.coalitions import all_masks, chunk, members, null_masks, to_mask


def test_members_and_to_mask_round_trip():
    assert members(0b1011) == [0, 1, 3]
    assert to_mask([0, 1, 3]) == 0b1011
    assert all(to_mask(members(m)) == m for m in range(512))


def test_all_masks_lists_every_non_empty_coalition_once():
    masks = all_masks(8)
    assert len(masks) == 255
    assert sorted(masks) == list(range(1, 256))


def test_chunks_cover_every_mask_exactly_once():
    masks = all_masks(8)
    parts = [chunk(masks, i, 7) for i in range(7)]
    assert sorted(m for p in parts for m in p) == sorted(masks)


def test_chunks_have_similar_total_coalition_size():
    # Attack cost grows with coalition size, so chunks should carry similar total size.
    masks = all_masks(8)
    loads = [sum(len(members(m)) for m in chunk(masks, i, 16)) for i in range(16)]
    assert max(loads) - min(loads) <= 8


def test_null_masks_are_the_null_model_plus_each_subset_of_partners():
    partners = [0, 3, 4, 7]
    masks = null_masks(partners, null_bit=8)
    assert len(masks) == 16 == len(set(masks))
    assert all(m >> 8 & 1 for m in masks)  # all include the null model...
    assert min(masks) >= 256  # ...so none collide with main-game masks 1..255
    assert {m & 0xFF for m in masks} == {to_mask(s) for s in _subsets(partners)}


def test_chunk_rejects_a_task_index_outside_0_to_k():
    import pytest
    with pytest.raises(ValueError):
        chunk(all_masks(3), 7, 7)


def _subsets(items):
    return [[x for k, x in enumerate(items) if r >> k & 1] for r in range(2 ** len(items))]
