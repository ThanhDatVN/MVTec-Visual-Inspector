"""Compare the operative public inputs while recording deliberate private-split omission."""

import hashlib


def compare_public_dataset(current: dict, reference: dict) -> dict:
    public = ('train', 'validation', 'test_public')
    private = ('test_private', 'test_private_mixed')
    a, b = current['split_listing'], reference['split_listing']
    fields_equal = ({k: v for k, v in current.items() if k != 'split_listing'}
                    == {k: v for k, v in reference.items() if k != 'split_listing'})
    public_equal = all(a.get(name) == b.get(name) and name in a and name in b for name in public)
    empty_hash = hashlib.sha256(b'[]').hexdigest()[:16]
    private_absent = all(a.get(name) in (None, empty_hash) for name in private)
    known_splits = not set(a).difference((*public, *private))
    return {'operative_fields_equal': fields_equal, 'public_split_ids_equal': public_equal,
            'current_private_splits_empty_or_absent': private_absent,
            'private_listing_differences': {name: {'reference': b.get(name), 'current': a.get(name)}
                                            for name in private if a.get(name) != b.get(name)},
            'operative_equal': fields_equal and public_equal and private_absent and known_splits}
