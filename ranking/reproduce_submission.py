"""Rebuild the Stepik #37 package from the three competition input files."""

import argparse
from base64 import b64decode
from hashlib import file_digest, sha256
from pathlib import Path
import subprocess
import sys
import time
import zlib

PACKER = Path(__file__).resolve().parents[1] / 'DS Bootcamp Classic ML + LLM 27w1' / 'pack_submission.py'
REFERENCE_SHA256 = '56f3240f620b1ba576d904da541cc306c98ae71aa16cc12d191f7936f9f6c735'
REFERENCE_TEST_ID = 'e67d5baccf816b64fcfcd41adbb07da8ddbd851b570cc7ddff737dcf96ea066c'
REFERENCE_RANKING_SHA256 = '0ccebab6451731d1b4aeee2808d2c4858d471cef7bb2a9fded983584d208baf2'


def run_stage(label, *args):
    print(f'[{label}] Start', flush=True)
    started = time.monotonic()
    subprocess.run([sys.executable, '-u', *map(str, args)], check=True)
    print(f'[{label}] Done in {time.monotonic() - started:.1f} s', flush=True)


def build_from_base(data, out):
    scores02 = out / 'submission-02.csv'
    scores05 = out / 'submission-05.csv'
    scores06 = out / 'submission-06.csv'
    scores20 = out / 'submission-20b.csv'
    scores34 = out / 'submission-34.csv'
    scores37 = out / 'submission-37.csv'
    package = out / 'submission-37-top10.txt'

    run_stage('2/7 #05', '-m', 'ranking.pctr_transforms', '--data', data,
              '--source', scores02, '--candidate', 'sqrt-0.1', '--output', scores05)
    run_stage('3/7 #06', '-m', 'ranking.idcg_poisson', '--data', data,
              '--previous', scores05, '--candidate', 'idcg-0.54', '--output', scores06)
    run_stage('4/7 #20b', '-m', 'ranking.history_features', '--data', data,
              '--previous', scores06, '--candidate', '20_recency', '--output', scores20)
    run_stage('5/7 #34', '-m', 'ranking.peer_title_similarity_experiment', '--data', data,
              '--export-only', '--idcg-csv', scores06, '--recency-csv', scores20, '--output', out)
    run_stage('6/7 #37', '-m', 'ranking.pairwise_query_title_submission', '--data', data,
              '--baseline', scores34, '--output-dir', out)
    run_stage('7/7 Stepik', PACKER, scores37, '--candidates', data / 'test.csv.gz',
              '--output', package)
    return package


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True, help='New or empty output directory')
    args = parser.parse_args()

    data = args.data.resolve()
    out = args.output.resolve()
    for name in ('train.csv.gz', 'test.csv.gz', 'sample_submission.csv'):
        if not (data / name).is_file():
            parser.error(f'Missing input: {data / name}')
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        parser.error(f'Output directory must be empty: {out}')
    out.mkdir(parents=True, exist_ok=True)
    run_stage('1/7 #02', '-m', 'ranking.predict_improved', '--data', data,
              '--variant', 'blend', '--output', out / 'submission-02.csv')
    package = build_from_base(data, out)

    with package.open('rb') as file:
        checksum = file_digest(file, 'sha256').hexdigest()
    print(f'SHA-256: {checksum}  {package}', flush=True)
    if checksum != REFERENCE_SHA256:
        header, test_id, encoded = package.read_text(encoding='ascii').splitlines()
        ranking_sha256 = sha256(zlib.decompress(b64decode(encoded))).hexdigest()
        same_ranking = (header, test_id, ranking_sha256) == (
            'BOOTCAMP-TOP10-1', REFERENCE_TEST_ID, REFERENCE_RANKING_SHA256,
        )
        detail = ('Candidate order matches; only the encoding differs.'
                  if same_ranking else 'Candidate fingerprint or order differs.')
        parser.exit(1, f'{detail} Expected file SHA-256: {REFERENCE_SHA256}\n')


if __name__ == '__main__':
    main()
