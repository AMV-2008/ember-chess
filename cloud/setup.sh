#!/bin/bash
# Runs on the cloud VM: builds Ember and starts the data generator as a service that
# restarts by itself (also after reboots or a spot eviction + restart).
# Data: ~/data/azure-MMDD-HHMM-data-NNN.txt (new prefix each start, nothing overwritten);
# finished files are counted and gzipped automatically; generation pauses below 3 GB free.
# Progress: ~/status.sh prints the same line as the laptop window plus totals.
# "./setup.sh --config-only" skips installing/building and only rewrites the service files.
set -e
cd ~
if [ "$1" != "--config-only" ]; then
  sudo apt-get update -qq && sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq build-essential > /dev/null
  if [ ! -x ~/.cargo/bin/cargo ]; then
    curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal > /dev/null
  fi
  mkdir -p ~/ember ~/data
  tar xzf ~/ember-src.tar.gz -C ~/ember
  cd ~/ember
  RUSTFLAGS="-C target-cpu=native" ~/.cargo/bin/cargo build --release --quiet
  gunzip -c openings.txt.gz > ~/data/openings.txt
  ./target/release/ember bench 12 | tail -1
  cd ~
fi

cat > ~/run-datagen.sh <<'RUN'
#!/bin/bash
# Wait while the disk is nearly full, then generate with a fresh file prefix.
# The live progress line (as in the laptop window) is kept in ~/data/status.txt.
D="$HOME/data"
FREE_KB=$(df --output=avail "$D" | tail -1)
if [ "$FREE_KB" -lt 3000000 ]; then echo "Paused: disk nearly full" > "$D/status.txt"; sleep 3600; exit 0; fi
"$HOME/ember/target/release/ember" datagen "$D/azure-$(date +%m%d-%H%M)-data" 100000000 "$(nproc)" 5000 "$D/openings.txt" 2>&1 \
  | stdbuf -oL tr '\r' '\n' \
  | while IFS= read -r l; do [ -n "$l" ] && printf '%s\n' "$l" > "$D/status.tmp" && mv -f "$D/status.tmp" "$D/status.txt"; done
RUN

cat > ~/status.sh <<ST
#!/bin/bash
D=$HOME/data
echo "Ember data generator on \$(hostname)   \$(TZ=Asia/Kolkata date '+%d %b %H:%M') IST"
echo "Service: \$(systemctl is-active ember-datagen)"
echo "Now: \$(tr -s ' ' < \$D/status.txt 2>/dev/null)"
DONE=\$(awk '{s+=\$1} END {print s+0}' \$D/counts.txt 2>/dev/null || echo 0)
CUR=\$(cat \$D/azure-*.txt 2>/dev/null | wc -l)
echo "Total positions saved (all runs): \$((DONE + CUR))"
echo "Data on disk: \$(du -sh \$D | cut -f1)   Free space: \$(df -h --output=avail \$D | tail -1 | tr -d ' ')"
ST
chmod +x ~/run-datagen.sh ~/status.sh

sudo tee /etc/systemd/system/ember-datagen.service > /dev/null <<UNIT
[Unit]
Description=Ember training data generator
After=network.target

[Service]
User=$USER
WorkingDirectory=$HOME/data
ExecStart=$HOME/run-datagen.sh
Restart=always
RestartSec=10
Nice=5

[Install]
WantedBy=multi-user.target
UNIT

# Every 15 minutes: count + gzip files idle for 15+ minutes; restart (= pause) if disk < 2 GB.
sudo tee /etc/cron.d/ember > /dev/null <<CRON
*/15 * * * * $USER for f in \$(find $HOME/data -maxdepth 1 -name 'azure-*.txt' -mmin +15); do wc -l < \$f >> $HOME/data/counts.txt && gzip -q \$f; done
*/15 * * * * root [ \$(df --output=avail $HOME/data | tail -1) -lt 2000000 ] && systemctl restart ember-datagen
CRON

sudo systemctl daemon-reload
sudo systemctl enable ember-datagen > /dev/null 2>&1
sudo systemctl restart ember-datagen
sleep 15
~/status.sh
