#!/data/data/com.termux/files/usr/bin/bash
# Training data for the next Ember network: Ember (v0.5 network) plays fast games against itself.
# usage: bash datagen.sh [threads, default 8]
# Data goes to Downloads/Ember-Data/phone-data-001.txt, -002.txt, ... (3 million positions each).
cd "$(dirname "$0")"
THREADS=${1:-8}
OUTDIR=~/storage/downloads/Ember-Data

if [ ! -x engines/ember ]; then
  echo "Ember isn't built yet. Run: bash ~/Ember-Phone-Kit/setup.sh"
  exit 1
fi
if [ ! -f books/openings.txt ]; then
  echo "books/openings.txt is missing. Unzip Ember-Phone-Datagen.zip again (see README.txt)."
  exit 1
fi
if ! mkdir -p "$OUTDIR" 2>/dev/null; then
  echo "Termux can't reach your Downloads folder. Run: termux-setup-storage  (tap Allow), then try again."
  exit 1
fi

trap 'echo' INT   # Ctrl+C stops Ember; the lines below still run
termux-wake-lock 2>/dev/null || true
echo "Ember is playing fast games against itself to make training data, on $THREADS cores."
echo "Data is saved to Downloads/Ember-Data as it goes, so stopping never loses much."
echo "Keep the phone charging, out of its case, somewhere cool. The screen can be off."
echo "To stop: tap CTRL on the extra-keys row, then C. Run this again later to continue."
echo
engines/ember datagen "$OUTDIR/phone-data" 1000000 "$THREADS" 5000 books/openings.txt
termux-wake-unlock 2>/dev/null || true
echo
echo "Stopped. Your data is in Downloads/Ember-Data."
