# Ember training-data generator for a Kaggle CPU notebook.
# The notebook needs just one line (with this dataset added as input):
#   import glob; exec(open(glob.glob('/kaggle/input/**/run.py', recursive=True)[0]).read())
# Ember (v0.5 network) plays fast games against itself for HOURS hours, then the data is
# compressed into /kaggle/working, which Kaggle keeps as the notebook's output.
import os, sys, glob, gzip, shutil, signal, subprocess, tarfile, time

HOURS = float(globals().get('HOURS', os.environ.get('EMBER_HOURS', 11.25)))  # Kaggle stops runs at 12 h
INPUT = os.environ.get('EMBER_INPUT', '/kaggle/input')
WORK = os.environ.get('EMBER_WORK', '/kaggle/working')
TMP = os.environ.get('EMBER_TMP', '/tmp/ember')
NODES = 5000

def log(msg):
    print(time.strftime('%H:%M:%S'), msg, flush=True)

os.makedirs(TMP, exist_ok=True)
# Find Ember: either the uploaded archive, or its files if Kaggle unpacked it.
for root, _, files in os.walk(INPUT):
    for f in files:
        p = os.path.join(root, f)
        if f.endswith('.tar.gz') or f.endswith('.tgz'):
            with tarfile.open(p) as t:
                t.extractall(TMP)
        elif f in ('ember-v3', 'ember-v2', 'openings.txt'):
            shutil.copy(p, os.path.join(TMP, f))
for f in ('ember-v3', 'ember-v2', 'openings.txt'):
    if not os.path.exists(os.path.join(TMP, f)):
        sys.exit(f'Missing {f}: add the Ember dataset as an input to this notebook.')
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
