## UDP streaming tests with dumped pulsar data. 

Checking the UDP streaming with the 127.0.0.0 locally, by simulating the fredda UDP stream. 

## Contents

1. [Overview](#1-overview)
2. [Uagse](#2-Usage)
3. [Verification](#3-Verification)


## 1. Overview

To simulate the working of online candidate pipeline, we use a offline dump of fredda and send it to local machine to test the workings. 
We stream the data to `lo` (127.0.0.1) and catch the packets being sent across using `run_cand_pipe`. 

## 2. Usage
 
```bash
udp_stream 
    <fredda_file> 
    -n 27 
    --port 5001 
    --delay 0.01 

```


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

## 3. Verification

Verifying if the output of UDP sniff and offline version is the same. 


