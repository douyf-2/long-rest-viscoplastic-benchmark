"""Read-only seal verification. Run using python -B."""
from pathlib import Path
import hashlib
import json
import re
import sys

ROOT = Path(__file__).resolve().parents[1]


def verify():
    readme = (ROOT / 'README.md').read_text(encoding='utf-8')
    rows = []
    # Use recorded line ranges only to retrieve the boundary strings, then locate
    # each boundary by unique whole-line equality (never substring matching).
    specs = [
        ('M1_PROTOCOL_DRAFT_V1.md', 14, 87, 10712, '685644e0cd2f42acb2834a820dd18546c723e45cd796c5ddc2478b4263bf5c44'),
        ('M1_PROTOCOL_DRAFT_V1.md', 89, 210, 13050, '13e62d462438ee8a63be630ede4b8bbbc57428cfaecb7797d76c30096dba81f5'),
        ('M1_PROTOCOL_V2.md', 37, 119, 14263, 'd7bca216dcd6502887e8d36c809e1a84761b8f15ccb686edcb979493228df0ab'),
        ('M1_PROTOCOL_V2.md', 121, 244, 14084, 'de809aeeb77cead572d29bbf6986144140d7bc80bdc2d0395013d10e3cb12827'),
        ('MAIN_PREDICTIONS_V1.md', 9, 65, 7445, 'c91d0fbd8c54f11467cab68de5cea96eec1a461bfccfc048380c8ef8b14df466'),
        ('PILOT_PROTOCOL.md', 7, 46, 5336, '1cb4444744f04d14a34395cb3e2fea5824fd51fea41b73d60c0cc57fbdd06b36'),
        ('PILOT_PROTOCOL_V2.md', 18, 63, 7313, '5cd90b0cc9c41f1981d59c558483ecf3adf75ce7ffcde8a648dd881eae16b7f7'),
        ('PILOT_PROTOCOL_V3.md', 9, 51, 5979, 'e99e60598bce060a4007542460bc9a9112d6044e900d6601872634f79789469c'),
        ('PILOT_PROTOCOL_V4.md', 18, 65, 6959, '4a859f6affc862b4ea2757410566c54b82019054a1603ce17c1576b2c1d03fe9'),
    ]
    pattern = r'^\| (\S+\.md) \| ([^|]+) \| (\d+)–(\d+) \| (\d+) \| ([0-9a-f]{64}) \|'
    for m in re.finditer(pattern, readme, re.M):
        f, _, a, b, n, h = m.groups()
        specs.append((f, int(a), int(b), int(n), h))
    for f, a, b, n, expected in specs:
        lines = (ROOT / f).read_text(encoding='utf-8').splitlines()
        start, end = lines[a-1], lines[b-1]
        assert start.startswith('## 0.') or start in ('## 1. 协议正文', '## 1. 协议节：数据、算法与输出'), (f, start)
        assert end.startswith('-----8<----- '), (f, end)
        assert lines.count(start) == lines.count(end) == 1, (f, 'nonunique boundary')
        i, j = lines.index(start), lines.index(end)
        data = ('\n'.join(lines[i:j+1]) + '\n').encode('utf-8')
        actual = hashlib.sha256(data).hexdigest()
        rows.append(dict(file=f, start=start, end=end, line_start=i+1,
                         line_end=j+1, bytes=len(data), expected_bytes=n,
                         expected=expected, actual=actual,
                         passed=actual == expected and len(data) == n))
    whole = {
        'MAIN_DESIGN_V0.md': '2e4345f6f0f3304be1ff6a120356e0d5eeadb06a3a9aa33e58ad0d81d3e21eb0',
        'm1/m1_model.py': '258fd2c3b15b2a1fb98dd33604fb5a2704f4e94909c09732340bf70f51200607',
        'm1/params_d12hr_55C.json': '9af33d2897ae33d4c35fcc0719555a65f38c5af19eb422784e75f8b613874c8c',
        'm1/m1_reference.py': 'df727ed9053d2ac3494806ace41034d2ab494fd6af461e45a0c1390a35d0cd31',
        'm1/run_verification.py': '2adfa893b101a78300c40ada5985570e84f7c56bfbb2ae3ab66a54cc1e9f8824',
    }
    for f, expected in whole.items():
        data = (ROOT / f).read_bytes()
        actual = hashlib.sha256(data).hexdigest()
        rows.append(dict(file=f, bytes=len(data), expected=expected,
                         actual=actual, passed=actual == expected))
    return rows


if __name__ == '__main__':
    result = verify()
    print(json.dumps(result, ensure_ascii=False, indent=2))
    passed = all(r['passed'] for r in result)
    print('ALL_PASS', passed)
    sys.exit(0 if passed else 1)
