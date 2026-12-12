Scripts used to generate training data on other machines:
  setup.sh          builds Ember on a Linux VM and runs the generator as a service (Azure)
  oracle-init.sh    first-boot script for an Oracle VM (fetches files from the Azure VM)
  kaggle-run.py     Kaggle notebook runner (12-hour CPU sessions)
  phone-datagen.sh  Termux (Android) data generator
  kaggle-gpu-train.py  trains a network on a Kaggle GPU (NVIDIA/CUDA) with bullet, converts it
                       to Ember's format (ember importnet); bullet/ember.rs is the training program
