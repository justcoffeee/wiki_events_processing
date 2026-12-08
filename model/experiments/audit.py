"""Verify original files, including the user-authorized folder migration."""
import argparse
from pathlib import Path
from common import HERE, ROOT, digest, new_run, read_json, write_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    before = read_json(HERE/'inventory_before.json')
    migration_file = ROOT/'model/layout_migration_20261022.json'
    migration = read_json(migration_file) if migration_file.exists() else {'files': []}
    relocated = {row['old_path']: row for row in migration['files']}
    known = {row['path'].replace('\\', '/') for row in before['files']}
    changed, missing = [], []
    authorized_updates = []
    for row in before['files']:
        old_path = row['path'].replace('\\', '/')
        moved = relocated.get(old_path)
        if moved and moved['sha256_before'] != row['sha256']:
            raise ValueError(f'Migration baseline differs from original inventory: {old_path}')
        path = ROOT/(moved['new_path'] if moved else old_path)
        expected_sha = moved['sha256_after'] if moved else row['sha256']
        expected_size = moved['bytes_after'] if moved else row['bytes']
        if expected_sha != row['sha256']:
            authorized_updates.append(str(path.relative_to(ROOT)))
        if not path.is_file():
            missing.append(str(path.relative_to(ROOT)))
        elif path.stat().st_size != expected_size or digest(path) != expected_sha:
            changed.append(str(path.relative_to(ROOT)))
    migration_changed = []
    for row in migration['files']:
        path = ROOT/row['new_path']
        if not path.is_file() or path.stat().st_size != row['bytes_after'] or digest(path) != row['sha256_after']:
            migration_changed.append(row['new_path'])
    unexpected = [str(p.relative_to(ROOT)) for p in ROOT.rglob('*')
                  if p.is_file() and '.git' not in p.parts and ROOT/'model' not in p.parents
                  and p.relative_to(ROOT).as_posix() not in known]
    result = dict(original_files=len(known), changed=changed, missing=missing,
                  authorized_content_updates=authorized_updates,
                  migration_files_checked=len(migration['files']), migration_changed=migration_changed,
                  added_outside_model=unexpected, passed=not(changed or missing or unexpected or migration_changed),
                  initial_git_status=before['git_status'])
    out = new_run(args.out)
    write_json(out/'audit.json', result)
    print(result)
    if not result['passed']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
