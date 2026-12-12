#!/bin/bash
# Copies the finished data files (.txt.gz) from the generator VM into the storage account's
# "drop" container, then you download them in the portal. Run it in Azure Cloud Shell (Bash):
#   curl -sfL https://raw.githubusercontent.com/AMV-2008/ember-chess/main/cloud/azure-collect.sh | bash
# Files are moved to ~/data/sent on the VM after upload, so each file is collected once.
# A write link valid for 3 hours is made in your own Cloud Shell; nothing secret is stored.
set -e
RG=${RG:-ember-rg}; VM=${VM:-ember-gen}
SA=$(az storage account list -g "$RG" --query "[0].name" -o tsv)
KEY=$(az storage account keys list -g "$RG" -n "$SA" --query "[0].value" -o tsv)
az storage container create -n drop --account-name "$SA" --account-key "$KEY" -o none
END=$(date -u -d '+3 hours' +%Y-%m-%dT%H:%MZ)
SAS=$(az storage container generate-sas -n drop --account-name "$SA" --account-key "$KEY" --permissions acw --expiry "$END" -o tsv)
URL="https://$SA.blob.core.windows.net/drop"
read -r -d '' REMOTE <<EOS || true
D=\$(ls -d /home/*/data | head -1); mkdir -p "\$D/sent"; n=0
for f in "\$D"/*.txt.gz; do
  [ -e "\$f" ] || continue
  b=\$(basename "\$f")
  curl -sf -X PUT -H 'x-ms-blob-type: BlockBlob' -H 'x-ms-version: 2021-08-06' -T "\$f" '$URL/'"\$b"'?$SAS' && mv "\$f" "\$D/sent/" && n=\$((n+1)) || echo "FAILED \$b"
done
echo "uploaded \$n files"; ls "\$D"/*.txt 2>/dev/null | sed 's/^/still writing: /'
EOS
echo "Uploading from $VM (takes a few minutes)..."
az vm run-command invoke -g "$RG" -n "$VM" --command-id RunShellScript --scripts "$REMOTE" --query "value[0].message" -o tsv
echo
echo "Now download: portal > Storage accounts > $SA > Storage browser > Blob containers > drop"
echo "Select the files > Download. Delete them there afterwards to keep storage free."
