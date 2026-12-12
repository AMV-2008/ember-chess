# Ember training-data generator for a Kaggle CPU notebook (Internet on, no accelerator).
# Notebook cell (builds the latest Ember from GitHub, so new versions need no changes):
#   FROM_GITHUB = True
#   import urllib.request; exec(urllib.request.urlopen("https://raw.githubusercontent.com/AMV-2008/ember-chess/main/cloud/kaggle-run.py").read())
# (Older way: attach the "Ember datagen" dataset with a prebuilt binary and run its run.py.)
# Ember plays fast games against itself for HOURS hours, then the data is compressed into
# /kaggle/working, which Kaggle keeps as the notebook's output.
import os, sys, glob, gzip, shutil, signal, subprocess, tarfile, time

HOURS = float(globals().get('HOURS', os.environ.get('EMBER_HOURS', 11.25)))  # Kaggle stops runs at 12 h
INPUT = os.environ.get('EMBER_INPUT', '/kaggle/input')
WORK = os.environ.get('EMBER_WORK', '/kaggle/working')
TMP = os.environ.get('EMBER_TMP', '/tmp/ember')
NODES = 5000
FROM_GITHUB = bool(globals().get('FROM_GITHUB', os.environ.get('EMBER_FROM_GITHUB', '')))
REPO = 'https://github.com/AMV-2008/ember-chess'

def log(msg):
    print(time.strftime('%H:%M:%S'), msg, flush=True)

os.makedirs(TMP, exist_ok=True)
def build_from_github():
    log('Building the latest Ember from GitHub...')
    cargo = shutil.which('cargo') or os.path.expanduser('~/.cargo/bin/cargo')
    if not os.path.exists(cargo):
        subprocess.run('curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal > /dev/null', shell=True, check=True)
        cargo = os.path.expanduser('~/.cargo/bin/cargo')
    src = os.path.join(TMP, 'src')
    shutil.rmtree(src, ignore_errors=True)
    subprocess.run(['git', 'clone', '-q', '--depth', '1', REPO, src], check=True)
    env = dict(os.environ, RUSTFLAGS='-C target-cpu=native')
    subprocess.run([cargo, 'build', '--release', '--quiet'], cwd=src, env=env, check=True)
    for f in ('ember-v3', 'ember-v2'):
        shutil.copy(os.path.join(src, 'target', 'release', 'ember'), os.path.join(TMP, f))
    with gzip.open(os.path.join(src, 'books', 'openings.txt.gz'), 'rb') as g, open(os.path.join(TMP, 'openings.txt'), 'wb') as o:
        shutil.copyfileobj(g, o)

# Find Ember: either the uploaded archive, or its files if Kaggle unpacked it.
for root, _, files in ([] if FROM_GITHUB else os.walk(INPUT)):
    for f in files:
        p = os.path.join(root, f)
        if f.endswith('.tar.gz') or f.endswith('.tgz'):
            with tarfile.open(p) as t:
                t.extractall(TMP)
        elif f in ('ember-v3', 'ember-v2', 'openings.txt'):
            shutil.copy(p, os.path.join(TMP, f))
if FROM_GITHUB or not all(os.path.exists(os.path.join(TMP, f)) for f in ('ember-v3', 'ember-v2', 'openings.txt')):
    build_from_github()
for f in ('ember-v3', 'ember-v2'):
    os.chmod(os.path.join(TMP, f), 0o755)

flags = open('/proc/cpuinfo').read()
engine = os.path.join(TMP, 'ember-v3' if (' avx2' in flags and ' bmi2' in flags) else 'ember-v2')
threads = os.cpu_count() or 4
cpu = next((l.split(':', 1)[1].strip() for l in flags.splitlines() if l.startswith('model name')), '?')
log(f'CPU: {cpu}, {threads} threads, engine {os.path.basename(engine)}')
bench = subprocess.run([engine, 'bench', '12'], capture_output=True, text=True)
log('speed test: ' + (bench.stdout + bench.stderr).strip().splitlines()[-1])

tag = time.strftime('%m%d-%H%M')
out_dir = os.path.join(TMP, 'out')
os.makedirs(out_dir, exist_ok=True)
prefix = os.path.join(out_dir, f'kaggle-{tag}-data')
log(f'Generating data for {HOURS} hours ({NODES} nodes per move)...')
with open(os.path.join(out_dir, 'datagen-log.txt'), 'w') as errlog:
    proc = subprocess.Popen(
        [engine, 'datagen', prefix, '100000000', str(threads), str(NODES), os.path.join(TMP, 'openings.txt')],
        stdout=subprocess.DEVNULL, stderr=errlog)
    start = time.time()
    end = start + HOURS * 3600
    last_report = start
    while proc.poll() is None and time.time() < end:
        time.sleep(min(30, max(1, end - time.time())))
        if time.time() - last_report >= 1800:
            last_report = time.time()
            n = sum(sum(1 for _ in open(p, 'rb')) for p in glob.glob(prefix + '-*.txt'))
            hrs = (time.time() - start) / 3600
            log(f'{n:,} positions after {hrs:.1f} h ({n / hrs / 1e6:.2f} million per hour)')
    if proc.poll() is None:
        proc.send_signal(signal.SIGINT)
        try:
            proc.wait(timeout=60)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()

total = 0
for p in sorted(glob.glob(prefix + '-*.txt')):
    data = open(p, 'rb').read()
    if data and not data.endswith(b'\n'):
        data = data[:data.rfind(b'\n') + 1]  # drop a half-written last line
    total += data.count(b'\n')
    dest = os.path.join(WORK, os.path.basename(p) + '.gz')
    with gzip.open(dest, 'wb', compresslevel=6) as g:
        g.write(data)
    log(f'saved {os.path.basename(dest)} ({os.path.getsize(dest) / 1e6:.0f} MB)')
hrs = (time.time() - start) / 3600
summary = f'{total:,} positions in {hrs:.2f} h on {threads} threads ({cpu})'
open(os.path.join(WORK, f'kaggle-{tag}-summary.txt'), 'w').write(summary + '\n')
log('Done: ' + summary)
