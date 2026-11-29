"""Validate preservation and package the completed local manuscript for review."""
import hashlib
import json
import re
import zipfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
P = ROOT / 'publication_2026'
S = P / 'stage_07'

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def save(path, value):
    path.write_text(json.dumps(value, indent=2) + '\n', encoding='utf-8')

def main():
    initial = json.loads((P / 'stage_06/initial_manifest.json').read_text())
    changed = [name for name, digest in initial['files'].items()
               if not (ROOT / name).is_file() or sha(ROOT / name) != digest]
    assert changed == ['publication_2026/STATUS.md'], changed
    assert sha(S / 'previous_STATUS.md') == initial['files']['publication_2026/STATUS.md']
    log = (S / 'publication_tests.log').read_text(encoding='utf-8-sig')
    failures = re.findall(r'^FAIL: (.+)$', log, re.M)
    assert 'Ran 36 tests' in log and 'FAILED (failures=4)' in log
    assert len(failures) == 4
    new_passes = re.findall(r'^test_.*\(test_manuscript\..*\).*ok$', log, re.M)
    assert len(new_passes) == 7, new_passes
    smoke = json.loads((S / 'smoke_result.json').read_text())
    build = json.loads((P / 'manuscript/build_record.json').read_text())
    summary = {
        'completed_utc': datetime.now(timezone.utc).isoformat(),
        'publication_suite': {'run': 36, 'passed': 32, 'failed': 4,
                              'failures': failures, 'new_manuscript_tests_passed': 7,
                              'log_sha256': sha(S / 'publication_tests.log')},
        'preservation': {'files_checked': len(initial['files']),
                         'only_changed_incoming_file': changed,
                         'previous_status_bytes_preserved': True},
        'representative_smoke': smoke,
        'documents': {d['document']: d['pages'] for d in build['documents']},
        'counts': {'figures': 8, 'tables': 9, 'equations': 9, 'references': 16},
        'latex_compiled': False,
        'git': 'Uncommitted: active profile makes .git read-only.',
        'limitations': 'Four inherited provenance failures remain unresolved; one smoke refit does not certify all historical fits.'
    }
    save(S / 'validation_summary.json', summary)
    for name in ['STATUS.md', 'FINAL_HANDOFF.md']:
        path = P / name
        text = path.read_text(encoding='utf-8').replace('November 28, 2026', 'November 29, 2026')
        path.write_text(text, encoding='utf-8')
    handoff = P / 'FINAL_HANDOFF.md'
    text = handoff.read_text(encoding='utf-8')
    marker = 'The independent manuscript tests reconstruct'
    if '32 passed' not in text:
        text = text.replace(marker, 'Final publication suite: **36 tests, 32 passed, four inherited provenance failures**. All seven new manuscript tests passed.\n\n' + marker)
    handoff.write_text(text, encoding='utf-8')
    archive = P / 'manuscript/review_package.zip'
    files = []
    for folder in ['manuscript', 'figures', 'tables', 'stage_06', 'stage_07']:
        for path in (P / folder).rglob('*'):
            if (path.is_file() and path != archive and
                not any(part in {'__pycache__', 'review_pages'} for part in path.parts) and
                path.name != 'completion_manifest.json' and path.suffix != '.pyc'):
                files.append(path)
    files += [P / n for n in ['claims.md', 'FINAL_HANDOFF.md', 'STATUS.md']]
    with zipfile.ZipFile(archive, 'w', zipfile.ZIP_DEFLATED) as z:
        for path in sorted(files):
            z.write(path, 'publication_2026/' + path.relative_to(P).as_posix())
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
    missing = []
    docs = [P / n for n in ['FINAL_HANDOFF.md', 'STATUS.md', 'claims.md',
                            'stage_06/HANDOFF.md', 'stage_07/HANDOFF.md',
                            'manuscript/PACKAGE_README.md', 'manuscript/paper_draft.md',
                            'manuscript/supplement.md']]
    for doc in docs:
        for target in re.findall(r'\]\(([^)]+)\)', doc.read_text(encoding='utf-8')):
            if '://' in target or target.startswith('#'):
                continue
            target = target.split('#')[0]
            if not (doc.parent / target).exists():
                missing.append([str(doc.relative_to(P)), target])
    for doc in (P / 'manuscript').glob('*.tex'):
        for target in re.findall(r'\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}', doc.read_text(encoding='utf-8')):
            if not (doc.parent / target).exists():
                missing.append([doc.name, target])
    assert not missing, missing
    manifest = {
        'completed_utc': datetime.now(timezone.utc).isoformat(),
        'archive': {'path': archive.relative_to(ROOT).as_posix(),
                    'bytes': archive.stat().st_size, 'sha256': sha(archive),
                    'entries': len(files), 'crc_check': 'passed'},
        'local_links_checked': [str(d.relative_to(P)) for d in docs],
        'missing_local_links': missing,
        'artifact_sha256': {str(p.relative_to(ROOT)): sha(p) for p in sorted(files)},
        'source_sha256': {str(p.relative_to(ROOT)): sha(p) for p in sorted(P.glob('*.py'))}
    }
    save(S / 'completion_manifest.json', manifest)
    print(json.dumps({'archive': manifest['archive'], 'preservation': summary['preservation'],
                      'tests': summary['publication_suite'], 'missing_links': missing}, indent=2))

if __name__ == '__main__':
    main()
