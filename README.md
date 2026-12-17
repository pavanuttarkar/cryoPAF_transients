# cryoPAF transient search pipeline


## The codebase is a proto-candidate pipeline for cryoPAF on Murriyang. 



## Contents
 
1. [Overview](#1-overview)
2. [Installation and dependencies](#2-Installation-and-dependencies)
3. [Quick Start](#3-Quick-start)

## 1. Overview
 
The code base takes the raw candidate list written by FREDDA (FDMT-based single-pulse search) and reduces it to a short list of unique burst candidates, then checks each one against the known-pulsar catalogue.
 
`run_cand_pipe` is the main driver. It runs three stages in one command:
 
1. **Cluster** the raw candidates of each beam in (time, DM) space with a DBSCAN variant, and keep the highest-S/N candidate of each cluster. We do a normalisation in the DM-time space to avoid being baised towards the DM distance, since DBSCAN does a eucildean distance calculation. 
2. **Attach sky positions** to the surviving candidates using a beam-position table (beam number to RA/Dec). Currently, this is read through a text file. However, we'd need to have mechanism to read it through some API from `GARRIWANG`.
3. **Cross-match** against a known-pulsar catalogue by sky separation and DM. Candidates that match are labelled with the pulsar name.


A flowchart for the pipeline is shown in [Figure 1](#A-graphical-overview-of-the-candidate-pipeline)
 
```
raw FREDDA candidates ──► cluster_mb()  ──► best candidate per cluster
   (S/N sampno secs         (per beam,          │
    boxcar idt dm           numba DBSCAN)       ▼
    beamno mjd)                          attach_beam_coords()  ◄── beam position file
                                                │
                                                ▼
                                          crossmatch()  ◄── known-pulsar catalogue
                                                │
                                  ┌─────────────┴─────────────┐
                                  ▼                           ▼
                            *_matches.txt               *_unique.txt
```



## 2. Installation and dependencies

```bash
python -m venv cryo_venv --prompt cryopipe
pip install -e .
```   

![A graphical overview of the candidate pipeline](FIGURES/cryoPAF_pipeline.png)
*Figure 1: A graphical overview of the candidate pipeline*


## 3. Quick start
 
```bash
# 1. One-off: fetch the ATNF catalogue and convert to a fast .npy file
python query_psrcat.py --out known_pulsars.csv --npy-out known_pulsars.npy
```

```bash
# 2. Run the pipeline. This will listen to any incoming packets from the UDP port given as the user input. 

## If using a written file:

run_cand_pipe  \
    --beams EXAMPLE/beam_positions_J1644.txt \
    --catalog src/known_pulsars.npy \
    --radius 2 \
    --dm-tol 0.1  \
    --npy 1  \
    --dt 0.911 \
    --min-samples 2 \
    -o cryo_pulsar_fake_non_UDP \
    -f EXAMPLE/cryo_fredda_cands_J1644.txt


## If the packets are flowing from a UDP port:

run_cand_pipe  \
        --beams EXAMPLE/beam_positions_J1644.txt \ # BEAM POSITIONS
        --catalog src/known_pulsars.npy \ #CATALOG
        --radius 2 \
        --dm-tol 0.1 \
        --npy 1  \ # NUMPY FILE?
        --dt 0.911 \ # TIME RESOLUTION 
        --min-samples 2 \ # MIN SAMPLE FOR CLUSTERING
        -o cryo_pulsar_fake \ # OUTPUT FILE DUMP
        --udp 127.0.0.1:5001   \ # UDP PACKET

```

```bash
# 3. Plotting candidates and posting to slack

export SLACK_BOT_TOKEN=<token>

plot_cands \
    -f cryo_fredda_cands.txt_unique.txt.beams_con \
    -fil CRYO_PULSAR/paf_261016_024337_B00.fil  \
    --dt 0.911  \
    -s 1  # Slack push

```

Posting the plots to slack will require the channel ID and slack token (only accessible internally). An example plot from the candidate pipeline is shown here: 


![Example candidate output](FIGURES/cand_0001_DM52.44_SN17.8.png)
*Figure 2: A example candidate plot*

 



