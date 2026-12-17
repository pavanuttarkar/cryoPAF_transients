## UDP streaming tests with dumped pulsar data. 

Checking the UDP streaming with the 127.0.0.0 locally, by simulating the fredda UDP stream. 

## Contents

1. [Overview](#1-overview)
2. [Uagse](#2-Usage)
3. [Verification](#3-Verification)


## 1. Overview

To simulate the working of online candidate pipeline, we use a offline dump of fredda and send it to local machine to test the workings. 
We stream the data to `lo` (127.0.0.1) and catch the packets being sent across using `run_cand_pipe`. 

Using fredda to generate candidates from J1752 observation - 

cudafdmt ../EXAMPLE/paf_261016_023057_B06.fil \
        ../EXAMPLE/paf_261016_023057_B07.fil \
        ../EXAMPLE/paf_261016_023057_B08.fil  \
        -d 8192 \
        -t 512 \
        -o cryo_fredda.txt \
        -m 1024 \
        -x 10 \
        -K 2 \
        -z 5


## 2. Usage

Run with UDP enabled: 
 
```bash
run_cand_pipe  
    --beams EXAMPLE/beam_positions_J1644.txt 
    --catalog src/known_pulsars.npy 
    --radius 2 
    --dm-tol 0.1  
    --npy 1  
    --dt 0.911 
    --min-samples 2 
    -o cryo_pulsar_fake_UDP 
    --udp 127.0.0.1:5001
```


```bash
udp_stream 
    <fredda_file> 
    -n 27 
    --port 5001 
    --delay 0.01 

```

Run locally on the file: 

```bash
run_cand_pipe
    --beams EXAMPLE/beam_positions_J1644.txt
    --catalog src/known_pulsars.npy
    --radius 2
    --dm-tol 0.1
    --npy 1
    --dt 0.911
    --min-samples 2
    -o cryo_pulsar_fake_non_UDP
    -f EXAMPLE/cryo_fredda_cands_J1644.txt
```

## 3. Verification

The verification can be made manually using `fredda_viewer`. 


![non UDP clustering](../FIGURES/Non_UDP_cands.png)
*Figure 1: non UDP clustered view with all cands from J1644-4559*

![UDP clustering](../FIGURES/UDP_cands.png)
*Figure 2: UDP clustered view with all cands from J1644-4559*

