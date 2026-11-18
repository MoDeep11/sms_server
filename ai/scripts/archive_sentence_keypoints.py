"""Archive each completed signer, verify every byte, then optionally remove raw JSONs."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import stat
import subprocess
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath


def emit(message: str) -> None:
    print(datetime.now(timezone.utc).isoformat(timespec="seconds"), message, flush=True)


def inventory(source: Path) -> dict[str, tuple[int, int, int]]:
    if source.is_symlink() or not source.is_dir():
        raise ValueError(f"not a real signer directory: {source}")
    result = {}
    pending = [(str(source), source.name)]
    while pending:
        parent, relative_parent = pending.pop()
        with os.scandir(parent) as entries:
            for entry in entries:
                relative = relative_parent + '/' + entry.name
                if entry.is_dir(follow_symlinks=False):
                    pending.append((entry.path, relative))
                    continue
                info = entry.stat(follow_symlinks=False)
                if not stat.S_ISREG(info.st_mode) or not entry.name.endswith('_keypoints.json'):
                    raise ValueError(f"unexpected source file: {entry.path}")
                result[relative] = (info.st_size, info.st_mtime_ns, info.st_ino)
    if not result:
        raise ValueError(f"empty source: {source}")
    return result


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, data: dict) -> None:
    temporary = path.with_suffix(path.suffix + '.partial')
    with temporary.open('w', encoding='utf-8') as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2)
        handle.write('\n')
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def create_archive(source: Path, destination: Path) -> None:
    env = dict(os.environ)
    env.pop('TAR_OPTIONS', None)
    subprocess.run([
        'tar', '--format=pax', '--use-compress-program=zstd -T2 -1',
        '-cf', str(destination), '-C', str(source.parent), '--', source.name,
    ], env=env, check=True)
    with destination.open('rb') as handle:
        os.fsync(handle.fileno())


def verify_archive(archive: Path, source: Path,
                   files: dict[str, tuple[int, int, int]]) -> None:
    env = dict(os.environ)
    env.pop('TAR_OPTIONS', None)
    # GNU tar compares each archived file's full content and metadata against
    # the original. This performs the same byte comparison in native code.
    comparison = subprocess.run([
        'tar', '--use-compress-program=zstd', '--compare', '--file', str(archive),
        '--directory', str(source.parent),
    ], env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if comparison.returncode:
        raise ValueError('content mismatch or archive integrity failure: '
                         + comparison.stdout[-2000:] + comparison.stderr[-2000:])
    seen = set()
    proc = subprocess.Popen([
        'tar', '--use-compress-program=zstd', '--list', '--file', str(archive),
    ], env=env, stdout=subprocess.PIPE, text=True)
    try:
        for line in proc.stdout:
            member = line.rstrip('\n')
            name = PurePosixPath(member)
            if name.is_absolute() or '..' in name.parts or not name.parts or name.parts[0] != source.name:
                raise ValueError(f"unexpected archive path: {member}")
            if member.endswith('/'):
                continue
            if member not in files or member in seen:
                raise ValueError(f"unexpected/duplicate archive member: {member}")
            seen.add(member)
        if proc.wait() != 0:
            raise ValueError('archive member/integrity check failed')
    except BaseException:
        proc.kill()
        proc.wait()
        raise
    finally:
        proc.stdout.close()
    if seen != set(files):
        raise ValueError(f"archive missing {len(set(files) - seen)} source files")
    if inventory(source) != files:
        raise ValueError('source changed during archival; raw data retained')


def pack_one(data_root: Path, number: int, *, delete_sources: bool = False,
             reserve_gb: float = 10) -> dict:
    signer = f'REAL{number:02d}'
    source = data_root / 'raw/sentence/keypoints-selected' / signer
    archives = data_root / 'raw/sentence/keypoints-archives'
    report_path = data_root / f'manifests/sentence-real{number:02d}-all-angles-extraction.json'
    extraction = json.loads(report_path.read_text())
    if not extraction.get('extraction_complete') or extraction.get('zip_signers') != [signer]:
        raise ValueError(f'{signer}: no matching completed extraction report')
    archives.mkdir(parents=True, exist_ok=True)
    archive = archives / f'{signer}.tar.zst'
    receipt = archives / f'{signer}.verified.json'
    if not source.exists():
        previous = json.loads(receipt.read_text())
        if not previous.get('verified') or sha256(archive) != previous['archive_sha256']:
            raise ValueError(f'{signer}: missing raw data and invalid archive receipt')
        previous['raw_removed'] = True
        write_json(receipt, previous)
        emit(f'{signer}: verified archive already present; raw source absent')
        return previous

    files = inventory(source)
    source_bytes = sum(v[0] for v in files.values())
    clip_names = {str(PurePosixPath(name).parent.name) for name in files}
    if (len(files) != extraction['selected_frames']
            or source_bytes != extraction['selected_bytes']
            or clip_names != set(extraction['samples'])):
        raise ValueError(f'{signer}: source does not match extraction report; refusing deletion')
    emit(f'{signer}: {len(files):,} files / {source_bytes / 1e9:.2f} GB; compressing')
    partial = archives / f'{signer}.tar.zst.partial'
    if not archive.exists() and not partial.exists():
        # Enough room even for a poorly compressible tar; processing is sequential.
        bound = int((source_bytes + len(files) * 3072) * 1.05 + 10_000_000)
        if shutil.disk_usage(archives).free < bound + int(reserve_gb * 1e9):
            raise ValueError(f'{signer}: insufficient workspace; raw data retained')
        create_archive(source, partial)
    candidate = archive if archive.exists() else partial
    emit(f'{signer}: compressed {candidate.stat().st_size / 1e9:.2f} GB; verifying every file')
    verify_archive(candidate, source, files)
    digest = sha256(candidate)
    if candidate == partial:
        partial.rename(archive)
    result = {
        'signer': signer, 'archive': str(archive), 'archive_sha256': digest,
        'verified': True, 'verification': 'complete member set and byte-for-byte comparison with original files; zstd stream checksum',
        'verified_at_utc': datetime.now(timezone.utc).isoformat(),
        'source_path': str(source), 'source_files': len(files), 'source_clips': len(clip_names),
        'source_bytes': source_bytes, 'source_allocated_bytes': extraction['selected_allocated_bytes'],
        'archive_bytes': archive.stat().st_size,
        'extraction_report_sha256': sha256(report_path), 'raw_removed': False,
    }
    write_json(receipt, result)
    if delete_sources:
        if inventory(source) != files:
            raise ValueError('source changed after verification; raw data retained')
        emit(f'{signer}: archive verified; removing only this signer raw directory')
        shutil.rmtree(source)
        result['raw_removed'] = True
        write_json(receipt, result)
    emit(f'{signer}: complete; free space {shutil.disk_usage(archives).free / 1e9:.2f} GB')
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, default=Path('/home/modeep/aaa/sms-data'))
    parser.add_argument('--start', type=int, default=1)
    parser.add_argument('--end', type=int, default=16)
    parser.add_argument('--delete-verified-sources', action='store_true')
    args = parser.parse_args()
    if not 1 <= args.start <= args.end <= 16:
        parser.error('range must be within 1..16')
    for number in range(args.start, args.end + 1):
        pack_one(args.data_root.resolve(), number, delete_sources=args.delete_verified_sources)


if __name__ == '__main__':
    main()
