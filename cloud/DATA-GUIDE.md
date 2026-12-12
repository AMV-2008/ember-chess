# Making training data yourself

Every source builds or runs the newest Ember, so new versions need nothing from you except
the PC (new .bat) and Azure (one update command). From past runs: one GitHub run ≈ 100M positions,
one Kaggle session ≈ 18M. Azure and the PC are slower but run nonstop.

## 1. GitHub (biggest source, free)

Start:
1. Repo → **Actions** → **Generate data** → **Run workflow**.
2. runners `5`, hours `5.5`, nodes `5000` → **Run workflow**.

Collect (after ~6 h, within 5 days or the files expire):
1. Open the finished run. Copy the number at the end of the page address (`.../actions/runs/NUMBER`).
2. **Actions** → **Publish data** → **Run workflow** → run_id `NUMBER`, tag `data-gh-MMDD` (today's date) → **Run workflow**.
3. Two minutes later it is under **Releases**. Done.

Run one at a time.

## 2. Kaggle (CPU notebook, free)

One-time setup in your Ember datagen notebook (**Edit**):
- Right panel → **Settings**: Accelerator **None**, Internet **On**.
- Replace the code cell with:
  ```python
  FROM_GITHUB = True
  import urllib.request; exec(urllib.request.urlopen("https://raw.githubusercontent.com/AMV-2008/ember-chess/main/cloud/kaggle-run.py").read())
  ```

Start: **Save Version** → **Save & Run All (Commit)** → **Save**. You can close the tab; it runs ~11.5 h.

Collect: open the notebook (not the editor) → **Output** → **Download** (one zip). Then start the next one.

Also cancel the old GPU notebook that is still queued: **Your Work** → that notebook → **Cancel**.

## 3. Azure (spot VM, uses student credit)

Open portal.azure.com → **Cloud Shell** icon (`>_`) → **Bash**. First, every time, pick the
student subscription (Cloud Shell starts on the university one):
```
az account set -s "Azure for Students"
```
Then paste one of these:

Status:
```
az vm run-command invoke -g ember-rg -n ember-gen --command-id RunShellScript --scripts "sudo -u ember /home/ember/status.sh" --query "value[0].message" -o tsv
```
Update to the newest Ember (do this after every release; keeps existing data):
```
az vm run-command invoke -g ember-rg -n ember-gen --command-id RunShellScript --scripts "curl -sfL https://raw.githubusercontent.com/AMV-2008/ember-chess/main/cloud/azure-update.sh | bash" --query "value[0].message" -o tsv
```
Collect:
```
curl -sfL https://raw.githubusercontent.com/AMV-2008/ember-chess/main/cloud/azure-collect.sh | bash
```
Then follow its last line: storage account → **Storage browser** → **Blob containers** → **drop** → select files → **Download**. Delete them there afterwards.

If a command says the VM is stopped (spot VMs get evicted): **Virtual machines** → **ember-gen** → **Start**. Generation restarts by itself.

Rules: use only the *Azure for Students* subscription. Never click **Upgrade**.

## 4. Your PC

Start: `Desktop\Ember-Datagen\Run-Datagen-v063.bat` (double-click). Close the window to stop; nothing is lost.
Keep it plugged in. Only one generator window at a time.

Collect: the files are in `Desktop\Ember-Datagen\v0.7-data`. Right-click the folder → **Compress to ZIP file** (Windows 10: **Send to** → **Compressed (zipped) folder**).

## 5. Hand the data over

GitHub data is already a release. For everything else (Kaggle zip, Azure files, PC zip):

1. Repo → **Releases** → **Draft a new release**.
2. Tag: `data-kaggle-MMDD`, `data-azure-MMDD` or `data-pc-MMDD` → **Create new tag**.
3. Drag the files in (2 GB max each). Tick **Set as a pre-release** → **Publish release**.

Then send Claude one message with the tags, e.g. *"data ready: data-gh-1214, data-kaggle-1214, data-pc-1215"*.
Claude checks the files, trains on Lightning and runs the match on GitHub.
