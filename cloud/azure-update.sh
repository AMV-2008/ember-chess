#!/bin/bash
# Updates the Azure generator VM to the latest Ember on GitHub (main) and restarts generation.
# Data already generated is kept. Run it from Azure Cloud Shell (replace the group/VM names
# if yours differ):
#   az vm run-command invoke -g ember-rg -n ember-gen --command-id RunShellScript \
#     --scripts "curl -sfL https://raw.githubusercontent.com/AMV-2008/ember-chess/main/cloud/azure-update.sh | bash"
set -e
U=$(stat -c %U /home/*/run-datagen.sh | head -1)
H=/home/$U
sudo -u "$U" bash -c "rm -rf $H/ember-new && mkdir $H/ember-new && cd $H/ember-new \
  && { git clone -q --depth 1 https://github.com/AMV-2008/ember-chess . 2>/dev/null \
       || curl -sfL https://github.com/AMV-2008/ember-chess/archive/refs/heads/main.tar.gz | tar xz --strip-components=1; } \
  && RUSTFLAGS='-C target-cpu=native' $H/.cargo/bin/cargo build --release --quiet"
echo "new build: $($H/ember-new/target/release/ember bench 12 | tail -1)"
systemctl stop ember-datagen
cp "$H/ember-new/target/release/ember" "$H/ember/target/release/ember"
systemctl start ember-datagen
sleep 20
sudo -u "$U" "$H/status.sh"
