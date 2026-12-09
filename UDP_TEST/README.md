## UDP streaming tests with dumped pulsar data. 

Checking the UDP streaming with the 127.0.0.0 locally, by simulating the fredda UDP stream. 

## Contents

1. [Overview](#1-overview)
2. [Uagse](#2-Usage)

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
