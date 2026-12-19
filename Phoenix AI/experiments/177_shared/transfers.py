"""Offline only. python -B transfers.py [output-folder] after compiling all widths.
Counts scheduled bytes, not physical memory traffic or measured latency.
"""
import csv
import struct
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / '174_predictive'  # The image used by 176.
PACKET = 1024  # 512 16-bit words in 163's layout.


def descriptors(path):
    data = path.read_bytes()
    count, size = struct.unpack_from('<II', data, 8)
    assert size == len(data), path
    totals, weights = Counter(), Counter()
    offset = 16
    for _ in range(count):
        op = data[offset]
        if op == 1:
            # The following address patch binds the transfer to a buffer and byte offset.
            assert data[offset+48] == 129, (path, offset)
            length = struct.unpack_from('<I', data, offset+16)[0] * 4
            arg, start = struct.unpack_from('<QQ', data, offset+80)
            totals[arg] += length
            if arg < 2:
                assert start % PACKET == length % PACKET == 0
                weights[arg, start//PACKET, length//PACKET] += 1
        offset += {1:48, 3:28, 0:24, 128:16, 129:48}[op]
    assert offset == size and set(totals) == set(range(5)), path
    return totals, weights


def expected(single, n, shared):
    # Match every weight descriptor at its original bank and packet address.
    result = Counter()
    for bank, base, size in single:
        if shared and size in (1547, 1063):
            result[bank, base, 4] += 1
            result[bank, base+5, 1538 if size == 1547 else 1058] += 1
            # Per-position convolution tail or attention header.
            if size == 1547:
                result[bank, base+1543, 4] += n
            else:
                result[bank, base+4, 1] += n
        elif shared and size == 3852:
            result[bank, base, 8] += 1
            result[bank, base+8, size-8] += 1
        else:
            result[bank, base, size] += n if not shared and size in (1547, 1063, 513, 5) else 1
            if not shared and size == 3852:
                result[bank, base, 8] += n-1
    return result


def audit():
    _, single = descriptors(OLD/'verify1.bin')
    assert Counter(size for _, _, size in single.elements()) == {
        1547:104, 1063:88, 513:192, 3852:192, 1921:192, 4:192, 5:8, 32032:8}
    matrix = (104*1536 + 88*1056 + 192*512)*PACKET
    for n in range(1, 5):
        row = dict(positions=n)
        for tag, folder in [('176', OLD), ('177', HERE)]:
            totals, actual = descriptors(folder/f'verify{n}.bin')
            wanted = expected(single, n, tag == '177')
            assert actual == wanted, (tag, n, 'missing', (wanted-actual).most_common(2),
                                      'extra', (actual-wanted).most_common(2))
            row[f'weights_{tag}'] = totals[0]+totals[1]
            row[f'io_{tag}'] = totals[2]
            row[f'kv_{tag}'] = totals[3]
            row[f'append_{tag}'] = totals[4]
            row[f'total_{tag}'] = totals.total()
        assert row['kv_176'] == row['kv_177'] == n*46137344
        assert row['append_176'] == row['append_177'] == n*90112
        row['matrix_repeat_bytes_removed'] = (n-1)*matrix
        row['weight_bytes_saved'] = row['weights_176']-row['weights_177']
        row['total_bytes_saved'] = row['total_176']-row['total_177']
        yield row


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Run with assertions enabled')
    rows = list(audit())
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE
    with (folder/'177-transfers.csv').open('w', newline='', encoding='utf8') as out:
        writer = csv.DictWriter(out, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(f"Width {row['positions']} scheduled MB {row['total_176']/1e6:.2f} -> "
              f"{row['total_177']/1e6:.2f}, matrix repeats removed {row['matrix_repeat_bytes_removed']/1e6:.2f} MB")
