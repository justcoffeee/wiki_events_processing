"""Hash protected repository files without touching previous runs."""
import argparse
import datetime as dt
import hashlib
import json
from pathlib import Path
import subprocess

SCOPE = Path(__file__).resolve().parent
ROOT = SCOPE.parents[2]
RUN = SCOPE / 'runs' / 'all_data_20261026_01'


def inventory():
    result = {}
    for path in ROOT.rglob('*'):
        if not path.is_file() or path.is_relative_to(SCOPE) or '.git' in path.relative_to(ROOT).parts:
            continue
        with path.open('rb') as stream:
            h = hashlib.file_digest(stream, 'sha256').hexdigest()
        result[path.relative_to(ROOT).as_posix()] = {'size': path.stat().st_size, 'sha256': h}
    return dict(sorted(result.items()))


def save(path, value):
    with path.open('x', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)


def main(mode):
    files = inventory()
    status = subprocess.run(['git', 'status', '--short'], cwd=ROOT, capture_output=True,
                            text=True, check=True).stdout
    if mode == 'before':
        path = RUN / 'audit_before.json'
        save(path, {'utc': dt.datetime.now(dt.timezone.utc).isoformat(),
                    'files': files, 'git_status': status})
        print(f'Protected files inventoried: {len(files)}', flush=True)
    else:
        prior = json.loads((RUN / 'audit_before.json').read_text(encoding='utf-8'))['files']
        changed = [key for key, value in prior.items() if files.get(key) != value]
        added = sorted(files.keys() - prior.keys())
        report = {'utc': dt.datetime.now(dt.timezone.utc).isoformat(),
                  'protected_files_checked': len(prior), 'changed': changed,
                  'added_outside_scope': added, 'git_status': status,
                  'passed': not changed and not added}
        save(RUN / 'audit_after.json', report)
        print(json.dumps(report, ensure_ascii=False), flush=True)
        if not report['passed']:
            raise RuntimeError('Protected files changed outside Llama zero_shot scope')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['before', 'after'])
    main(parser.parse_args().mode)
