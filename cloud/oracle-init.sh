#!/bin/bash
# Ember datagen bootstrap for the Oracle VM (runs once as root on first boot).
# Fetches Ember from the Azure VM (port opened only to this machine), then runs setup.
U=ubuntu; H=/home/$U; A=http://<azure-vm-ip>:8080
until curl -fsS --max-time 120 $A/ember-src.tar.gz -o $H/ember-src.tar.gz; do sleep 30; done
curl -fsS $A/setup.sh -o $H/setup.sh
curl -fsS $A/azure.pub >> $H/.ssh/authorized_keys
sed -i 's/azure-/oracle-/g' $H/setup.sh
chown $U:$U $H/ember-src.tar.gz $H/setup.sh
chmod +x $H/setup.sh
sudo -u $U -H bash -c 'cd ~ && ./setup.sh > setup.log 2>&1'
