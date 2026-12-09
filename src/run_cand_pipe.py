import argparse
from src.run_cluster_udp import * 
from src.pulsar_crossmatch import read_beam_positions, \
                              attach_beam_coords, \
                              crossmatch, \
                              load_local_catalog, \
                              save_csv




def main():
    p = argparse.ArgumentParser(description="Cluster FREDDA/FDMT candidates.")
    p.add_argument("-f",                                                            
                    "--file",                                                       
                    #required=True,                                                  
                    help="candidate file (S/N sampno secs boxcar idt dm beam mjd)") 
    p.add_argument("--dt",                                                          
                    type=float,                                                     
                    required=True,                                                  
                    help="sample time in milliseconds, e.g. 1.28")                  
    p.add_argument("--eps",                                                         
                    type=float,                                                     
                    default=1.0,                                                    
                    help="DBSCAN eps in boxcar widths (default 1)")                 
    p.add_argument("--min-samples",                                                 
                    type=int,                                                       
                    default=2,                                                      
                    help="DBSCAN min_samples (default 2)")                          
    p.add_argument("-o",                                                            
                    "--outfile",                                                    
                    type=str,                                                       
                    default=2,                                                      
                    help="Clustered outputfile")                                    

    p.add_argument("--candidates-have-radec",
                    action="store_true",
                    help="Set if candidate file already contains ra/dec columns "
                        "instead of beamno")
    p.add_argument("--beams", 
                    default=None,
                    help="Path to beam position file (beamno, ra, dec). "
                        "Required unless --candidates-have-radec")
    p.add_argument("--catalog", 
                    default=None,
                    help="Path to local known-pulsar catalog CSV (name, ra, dec, dm)")
    p.add_argument("--use-atnf", 
                    action="store_true",
                    help="Fetch known-pulsar catalog live from ATNF via psrqpy")
    p.add_argument("--radius", 
                    type=float, 
                    default=0.5,
                    help="Positional match radius in degrees (default: 0.5)")
    p.add_argument("--dm-tol", 
                    type=float, 
                    default=0.1,
                    dest="dm_tol",
                    help="Fractional DM tolerance, e.g. 0.1 = 10%% (default: 0.1)")
    p.add_argument("--dm-tol-beam-com", 
                    type=float, 
                    default=0.1,
                    dest="dm_tol_beam_con",
                    help="DM tolerence for beam coincidencing in DMunits (default: 1 pc cm^-3)")
    p.add_argument("--dm-abs-tol", 
                    type=float, 
                    default=None, 
                    dest="dm_abs_tol",
                   help="Absolute DM tolerance in %% (overrides --dm-tol if set)")
    p.add_argument("--out",
                    default="matches.csv",
                    help="Output CSV path for matches (default: matches.csv)")
    p.add_argument("--out_unq",
                    default="unique.csv",
                    help="Output CSV path for unique sources (default: unique.csv)")
    p.add_argument("--all", 
                    action="store_true",
                    help="Write all candidates with nearest-match info, "
                        "not just confirmed matches")
    p.add_argument("--npy_file", 
                    default=1,
                    help="Use npy files? Default=1")
    p.add_argument("--udp",
                    default=None,
                    help="UD port if using UDP, e.g., 127.0.0.0:5001")
    p.add_argument("--interval",
                    type=float,
                    default=5.0,
                    help="with --udp: run clustering + crossmatch every this many seconds (default 5)")
    p.add_argument("--hold",
                    type=float,
                    default=1.0,
                    help="with --udp: a cluster whose newest candidate is within this many seconds "
                         "of the newest candidate received is carried over to the next interval "
                         "instead of being written, so it is not split (default 1)")



    args = p.parse_args()

    
    if args.file is None and args.udp is None:
        p.error("-f/--file is required unless --udp is given")
    if args.udp is not None:
        run_udp(args)
        return

    fredda_cands, labels, beams = cluster_mb(args.file,
                                         dt=args.dt * 1e-3,
                                         eps=args.eps,
                                         min_samples=args.min_samples, 
                                         )


    for b in beams:
        lab = labels[fredda_cands['beamno'] == b]
        print(f"beam {b}: {len(lab)} candidates -> {len(np.unique(lab[lab >= 0]))} clusters, "
              f"{(lab == -1).sum()} noise")
    print(f"total: {len(labels)} candidates -> {len(np.unique(labels[labels >= 0]))} clusters, "
          f"{(labels == -1).sum()} noise")

    valid = np.flatnonzero(labels >= 0)
    order = valid[np.lexsort((fredda_cands['sn'][valid], labels[valid]))]
    uniq, first, counts = np.unique(labels[order], return_index=True, return_counts=True)
    best = order[first + counts - 1]                        # highest S/N per cluster

    np.savetxt(f"{args.outfile}_clustered.txt",
               np.column_stack([fredda_cands['sn'][best],
                                fredda_cands['sampno'][best],
                                fredda_cands['secs'][best],
                                fredda_cands['boxcar'][best],
                                fredda_cands['idt'][best],
                                fredda_cands['dm'][best],
                                fredda_cands['beamno'][best],
                                fredda_cands['mjd'][best],
                                uniq,
                                counts]),
               fmt=["%.2f", "%d", "%.4f", "%d", "%d", "%.2f", "%d", "%.6f", "%d", "%d"],
               header="sn  sampno  secs  boxcar  idt  dm  beamno  mjd  cluster  ncands")

    noise = np.flatnonzero(labels < 0)
    np.savetxt(f"{args.outfile}_noise_candidates.txt",
               np.column_stack([noise,
                                fredda_cands['sn'][noise],
                                fredda_cands['secs'][noise],
                                fredda_cands['dm'][noise],
                                fredda_cands['boxcar'][noise],
                                fredda_cands['beamno'][noise]]),
               fmt=["%d", "%.2f", "%.4f", "%.2f", "%d", "%d"],
               header="index  sn  secs  dm  boxcar  beamno")




    #Converting to clustered dtype for pulsar 
    cands       =       np.empty((len(fredda_cands['sn'][best])), dtype=CAND_DTYPE_CLS)
    fields = ['sn', 'sampno', 'secs', 'boxcar', 'idt', 'dm', 'beamno', 'mjd']

    for name in fields:
        cands[name] = fredda_cands[name][best]
    cands['cls']        =       uniq
    cands['ncands']     =       counts

    # --- candidates ---                                                                          
    beams = read_beam_positions(args.beams)                                                   
    cands = attach_beam_coords(cands, beams)                                                  
                                                                                                  
    print(f"[INFO] Loaded {len(cands)} candidates")                                               
                                                                                                  
    # --- catalog ---                                                                             
    if args.catalog:                                                                              
        catalog = load_local_catalog(args.catalog, args.npy_file)                                 
    else:                                                                                         
        sys.exit("Provide --catalog <file>")                                                      
                                                                                                  
    print(f"[INFO] Catalog has {len(catalog)} known pulsars")                                     
                                                                                                  
    # --- cross-match ---                                                                         
    result = crossmatch(                                                                          
        cands,                                                                                    
        catalog,                                                                                  
        radius_deg=args.radius,                                                                   
        dm_tol_frac=args.dm_tol,                                                                  
        dm_tol_abs=args.dm_abs_tol,                                                               
    )                                                                                             
                                                                                                  
    n_match = int(result["is_match"].sum())                                                       
    print(f"[INFO] {n_match} / {len(result)} candidates matched a known pulsar "                  
          f"(radius<={args.radius} deg, dm_tol={args.dm_abs_tol or args.dm_tol})")                
                                                                                                  
    out = result if args.all else result[result["is_match"]]                                      
    unq = result if args.all else result[np.where(result["is_match"]==False)[0]]                  
    save_csv(f"{args.file}_matches.txt", out)                                                                       
    save_csv(f"{args.file}_unique.txt", unq)                                                                   
    print(f"[INFO] Wrote {len(out)} rows to {args.out}")                                          
                                                                                                  

    #The triggeres are generated using f"{args.file}_unique.txt", the next step would be to 
    #do beam co-incidencing. However, to keep latency in check, we are not doing this at this
    #stage. Future inprovemnets and beanch makring will be made to enable this here. 

    #-- Pavan, OCT 26 2026

def run_udp(args):
    """UDP mode: read continuously and run clustering + crossmatch every --interval
    seconds, appending the results to the output files. Stop with Ctrl+C.

    A cluster whose newest candidate is within --hold seconds of the newest candidate
    received could still grow, so its candidates are carried over and clustered again
    with the next interval. When an interval brings nothing new, or on Ctrl+C,
    everything left is written."""
    dt = args.dt * 1e-3

    if not args.catalog:
        sys.exit("Provide --catalog <file>")


    beam_pos = read_beam_positions(args.beams)
    catalog  = load_local_catalog(args.catalog, args.npy_file)
    print(f"[INFO] Catalog has {len(catalog)} known pulsars")

    host, port = args.udp.split(':')
    sock = open_socket(host, int(port))       # stays open: packets queue in the kernel while we process
    print(f"[INFO] Listening on {args.udp}, processing every {args.interval} s (Ctrl+C to stop)")

    f_cls   = open(f"{args.outfile}_clustered.txt", "w")
    f_noise = open(f"{args.outfile}_noise_candidates.txt", "w")
    f_match = open(f"{args.outfile}_matches.txt", "w")
    f_unq   = open(f"{args.outfile}_unique.txt", "w")
    f_cls.write("# sn  sampno  secs  boxcar  idt  dm  beamno  mjd  cluster  ncands\n")
    f_noise.write("# index  sn  secs  dm  boxcar  beamno\n")

    carry     = np.empty(0, dtype=CAND_DTYPE)     # candidates held back for the next interval
    carry_idx = np.empty(0, dtype=np.int64)       # their running index (for the noise file)
    disp      = None
    n_seen    = 0                                 # candidates received so far
    n_cls     = 0                                 # clusters written so far (keeps ids unique)
    first_csv = True
    stop      = False
    interval  = 0

    while not stop:
        new, stop = read_for(sock, args.interval)
        interval += 1
        batch = np.concatenate([carry, new])
        idx   = np.concatenate([carry_idx, np.arange(n_seen, n_seen + len(new))])
        n_seen += len(new)
        if len(batch) == 0:
            continue

        if disp is None:                          # sweep [s per DM unit], from the first data
            ok = batch['idt'] > 0
            if ok.any():
                disp = dt / np.median(batch['dm'][ok] / batch['idt'][ok])
        _, labels, _ = cluster_mb(None, 
                                  dt, 
                                  args.eps, 
                                  args.min_samples,
                                  cands=batch, 
                                  disp=disp if disp is not None else 0.0)

        # which candidates are final, and which are carried over to the next interval
        if stop or len(new) == 0:
            cutoff = np.inf
        else:
            cutoff = batch['secs'].max() - args.hold
        final = (labels < 0) & (batch['secs'] < cutoff)
        for c in np.unique(labels[labels >= 0]):
            members = labels == c
            if batch['secs'][members].max() < cutoff:
                final |= members
        carry, carry_idx = batch[~final], idx[~final]
        fredda_cands, labels, idx = batch[final], labels[final], idx[final]

        # --- clustered + noise files (same columns as file mode) ---
        valid = np.flatnonzero(labels >= 0)
        order = valid[np.lexsort((fredda_cands['sn'][valid], labels[valid]))]
        uniq, first, counts = np.unique(labels[order], return_index=True, return_counts=True)
        best = order[first + counts - 1]                    # highest S/N per cluster
        uniq = n_cls + np.arange(len(uniq))                 # cluster ids unique over the run
        n_cls += len(uniq)

        np.savetxt(f_cls,
                   np.column_stack([fredda_cands['sn'][best],
                                    fredda_cands['sampno'][best],
                                    fredda_cands['secs'][best],
                                    fredda_cands['boxcar'][best],
                                    fredda_cands['idt'][best],
                                    fredda_cands['dm'][best],
                                    fredda_cands['beamno'][best],
                                    fredda_cands['mjd'][best],
                                    uniq,
                                    counts]),
                   fmt=["%.2f", "%d", "%.4f", "%d", "%d", "%.2f", "%d", "%.6f", "%d", "%d"])

        noise = np.flatnonzero(labels < 0)
        np.savetxt(f_noise,
                   np.column_stack([idx[noise],
                                    fredda_cands['sn'][noise],
                                    fredda_cands['secs'][noise],
                                    fredda_cands['dm'][noise],
                                    fredda_cands['boxcar'][noise],
                                    fredda_cands['beamno'][noise]]),
                   fmt=["%d", "%.2f", "%.4f", "%.2f", "%d", "%d"])

        # --- crossmatch this interval's clusters ---
        n_match = 0
        if len(best):
            cands = np.empty(len(best), dtype=CAND_DTYPE_CLS)
            for name in ['sn', 'sampno', 'secs', 'boxcar', 'idt', 'dm', 'beamno', 'mjd']:
                cands[name] = fredda_cands[name][best]
            cands['cls']    = uniq
            cands['ncands'] = counts
            cands  = attach_beam_coords(cands, beam_pos)
            result = crossmatch(cands, catalog,
                                radius_deg=args.radius,
                                dm_tol_frac=args.dm_tol,
                                dm_tol_abs=args.dm_abs_tol)
            n_match = int(result["is_match"].sum())
            out = result if args.all else result[result["is_match"]]
            unq = result if args.all else result[np.where(result["is_match"]==False)[0]]
            save_csv(f_match, out, write_header=first_csv)
            save_csv(f_unq,   unq, write_header=first_csv)
            first_csv = False

        for f in (f_cls, f_noise, f_match, f_unq):
            f.flush()
        print(f"[INTERVAL {interval}] {len(new)} new candidates; wrote {len(uniq)} clusters, "
              f"{len(noise)} noise, {n_match} matched; {len(carry)} carried over")

    sock.close()
    for f in (f_cls, f_noise, f_match, f_unq):
        f.close()
    print(f"[INFO] Stopped. {n_seen} candidates received, {n_cls} clusters written to "
          f"{args.outfile}_clustered.txt, matches in {args.outfile}_matches.txt")

 
if __name__ == "__main__":
    main()


