# Trains an Ember network on a Kaggle GPU (NVIDIA, CUDA) with bullet, then converts it to
# Ember's .nnue format. Needs: Accelerator = GPU, Internet = on, and Ember data (.txt or
# .txt.gz, "fen;score;result" lines) attached as notebook inputs.
#
# Notebook cell (settings below are optional; defaults shown):
#   HIDDEN, EPOCHS, WDL, NET_ID, VAL = 256, 20, 0.15, "gpu-net", "auto"
#   import subprocess; subprocess.run("curl -sL https://raw.githubusercontent.com/AMV-2008/"
#       "ember-chess/main/cloud/kaggle-gpu-train.py -o t.py", shell=True, check=True)
#   exec(open("t.py").read())
#
# VAL = "auto" holds out the last input file (a whole file, not random positions) as the
# validation set; VAL = "<substring>" holds out every file whose name contains it.
import glob, gzip, os, shutil, subprocess, sys, time

g = globals()
HIDDEN = int(g.get("HIDDEN", os.environ.get("HIDDEN", 256)))
EPOCHS = int(g.get("EPOCHS", os.environ.get("EPOCHS", 20)))
WDL = float(g.get("WDL", os.environ.get("WDL", 0.15)))
NET_ID = str(g.get("NET_ID", os.environ.get("NET_ID", "gpu-net")))
VAL = str(g.get("VAL", os.environ.get("VAL", "auto")))
BULLET_COMMIT = "d8a6bee2654fa47c2ac826a5562d72287d703016"
REPO = "https://github.com/AMV-2008/ember-chess"
RAW = "https://raw.githubusercontent.com/AMV-2008/ember-chess/main"
TMP = "/kaggle/temp" if os.path.isdir("/kaggle") else "/tmp/ember-gpu"
OUT = "/kaggle/working" if os.path.isdir("/kaggle/working") else os.getcwd()
os.makedirs(TMP, exist_ok=True)
t0 = time.time()


def sh(cmd, cwd=None):
    print(f"[{time.time() - t0:6.0f}s] $ {cmd}", flush=True)
    subprocess.run(cmd, shell=True, check=True, cwd=cwd)


# 1. Tools: GPU check, CUDA toolkit, Rust.
sh("nvidia-smi --query-gpu=name,memory.total --format=csv")
cuda = os.environ.get("CUDA_PATH") or ("/usr/local/cuda" if os.path.isdir("/usr/local/cuda") else "")
if not cuda or not os.path.exists(f"{cuda}/bin/nvcc"):
    sys.exit("CUDA toolkit (nvcc) not found: is the GPU accelerator on?")
os.environ["CUDA_PATH"] = cuda
os.environ["PATH"] = f"{os.path.expanduser('~/.cargo/bin')}:{cuda}/bin:{os.environ['PATH']}"
os.environ["LD_LIBRARY_PATH"] = f"{cuda}/lib64:{os.environ.get('LD_LIBRARY_PATH', '')}"
sh("nvcc --version | tail -2")
if not shutil.which("cargo"):
    sh("curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal > /dev/null")

# 2. Sources: bullet (pinned) + Ember's training program for it, and Ember itself.
bullet = f"{TMP}/bullet"
if not os.path.isdir(bullet):
    sh(f"git clone -q https://github.com/jw1912/bullet {bullet}")
    sh(f"git checkout -q {BULLET_COMMIT}", cwd=bullet)
sh(f"curl -sfL {RAW}/cloud/bullet/ember.rs -o examples/ember.rs", cwd=bullet)
toml = f"{bullet}/crates/bullet_lib/Cargo.toml"
text = open(toml).read()
if 'name = "ember"' not in text:
    text = text.replace('[[example]]\nname = "simple"', '[[example]]\nname = "ember"\npath = "../../examples/ember.rs"\n\n[[example]]\nname = "simple"', 1)
    open(toml, "w").write(text)
ember = f"{TMP}/ember"
if not os.path.isdir(ember):
    sh(f"git clone -q --depth 1 {REPO} {ember}")

# 3. Build.
sh("cargo build -r --quiet --package bullet-utils", cwd=bullet)
sh("cargo build -r --quiet --features cuda --example ember", cwd=bullet)
sh('RUSTFLAGS="-C target-cpu=native" cargo build -r --quiet', cwd=ember)
utils = f"{bullet}/target/release/bullet-utils"

# 4. Data: Ember text -> bulletformat, validation = whole held-out files.
files = sorted(set(glob.glob("/kaggle/input/**/*.txt.gz", recursive=True) + glob.glob("/kaggle/input/**/*-data-*.txt", recursive=True)))
files = [f for f in files if "openings" not in os.path.basename(f)]
if not files:
    sys.exit("No Ember data found under /kaggle/input: attach the data as notebook inputs.")
if VAL == "auto":
    val_files = [files[-1]] if len(files) > 1 else []
elif VAL in ("", "none"):
    val_files = []
else:
    val_files = [f for f in files if VAL in os.path.basename(f)]
train_files = [f for f in files if f not in val_files]
print("train files:", *[os.path.basename(f) for f in train_files], sep="\n  ")
print("validation files:", *[os.path.basename(f) for f in val_files] or ["(none)"], sep="\n  ")


def to_text(paths, out_path):
    n = 0
    with open(out_path, "w") as out:
        for p in paths:
            opener = gzip.open if p.endswith(".gz") else open
            with opener(p, "rt") as f:
                for line in f:
                    parts = line.strip().split(";")
                    if len(parts) == 3 and parts[0]:
                        out.write(f"{parts[0]} | {parts[1]} | {parts[2]}\n")
                        n += 1
    return n


n_train = to_text(train_files, f"{TMP}/train.txt")
sh(f"{utils} convert --from text --input {TMP}/train.txt --output {TMP}/train.data")
os.remove(f"{TMP}/train.txt")
sh(f"{utils} shuffle --input {TMP}/train.data --output {TMP}/train.shuf.data --mem-used-mb 8192")
os.remove(f"{TMP}/train.data")
val_arg = ""
if val_files:
    to_text(val_files, f"{TMP}/val.txt")
    sh(f"{utils} convert --from text --input {TMP}/val.txt --output {TMP}/val.data")
    sh(f"{utils} shuffle --input {TMP}/val.data --output {TMP}/val.shuf.data --mem-used-mb 2048")
    os.remove(f"{TMP}/val.txt")
    val_arg = f"{TMP}/val.shuf.data"
print(f"{n_train:,} training positions", flush=True)

# 5. Train on the GPU.
sh(f"{bullet}/target/release/examples/ember {TMP}/train.shuf.data {n_train} {EPOCHS} {WDL} {HIDDEN} {NET_ID} {val_arg}", cwd=TMP)

# 6. Convert to Ember's format and keep the results.
raw = f"{TMP}/checkpoints/{NET_ID}-{EPOCHS}/raw.bin"
expected = (768 * HIDDEN + HIDDEN + 2 * HIDDEN + 1) * 4
size = os.path.getsize(raw)
print(f"raw.bin: {size} bytes (expected {expected})", flush=True)
shutil.copy(raw, f"{OUT}/{NET_ID}-raw.bin")
if HIDDEN == 256 and size == expected:
    sh(f"{ember}/target/release/ember importnet {raw} {OUT}/{NET_ID}.nnue")
for log in glob.glob(f"{TMP}/checkpoints/**/*.txt", recursive=True) + glob.glob(f"{TMP}/checkpoints/*log*", recursive=True):
    shutil.copy(log, OUT)
print(f"done in {(time.time() - t0) / 60:.1f} min; outputs in {OUT}:", os.listdir(OUT), flush=True)
