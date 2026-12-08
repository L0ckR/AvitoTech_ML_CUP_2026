# Frozen sequence features in the native supervised FDX

The rich density-sampled FDX uses 20 context and eight bounded co-visit inputs. This pilot restores the six published trajectory inputs using three heads of the bounded, source-only SASRec encoder. Candidate heads for next unseen feed item and next unseen item supply two raw within-feed standardized values and two ranked inputs. The largest learned similarity to the most recent 32 history items supplies the third ranked input. A sixth input records score availability. The native ranker expands the six input columns to nine effective dense coordinates.

The supervised pilot initializes all three arms from the same rich 160,000-feed checkpoint chosen on 2,052 early feeds. It copies old columns, remaps their weight positions and initializes new weight coordinates to zero. A matched 24,576-feed panel is selected by clipped target density inside the 630,241-feed common roster, excluding feeds from the ranker parent and known buyers observed in its train panel, val or test. The pilot has 2,137,360 candidate rows. Each arm gets the same 342 batches, dropout seed and position-corrected objective for one epoch.

| Arm | Inputs |
| --- | --- |
| control | All six stored values zero |
| shuffled | Six-vector jointly permuted inside its original slate and category |
| trajectory | Frozen encoder output for that candidate and history |

The source encoder uses the common roster with known val and test buyers excluded. Its source-only graph teacher has a separate checked roster. The pilot generates its own train features and replays seven full batches on each evaluation split to check that the cached exports agree with the actual epoch-three encoder.

Run `experiments/target_040/dec05_native_trajectory/run.sh --smoke` for the CPU regression check using 10 real source feeds and randomly initialized sequence weights. The test verifies dense-weight transfer, row scatter, shuffling and backpropagation into the new columns.

The main queue invokes `experiments/target_040/dec05_native_trajectory/run.sh` after SASRec exports have finished. The wrapper trains three GPU arms and runs the official scorer on CPU. It writes predictions, checkpoints, receipts, and template-verified parquet to `/mnt/c/Users/doly2/AppData/Local/AvitoTech_ML_CUP_2026/dec05_native_trajectory`. The unblended control and treatment are evaluated on all 14,423 official feeds and 4,811 later feeds. Results include paired buyer bootstrap intervals, a fixed 12.5% normalized-score blend against each strong gradient anchor, and the share chosen on the earlier buyer-separated 2,052 feeds. The historical comparison inherits the source coverage of its anchor.

| Model | All 14,423 | Later 4,811 |
|---|---:|---:|
| Rich FDX before additional training | 0.381388 | 0.383386 |
| Continued training with zero inputs | 0.382364 | 0.383973 |
| Continued training with shuffled inputs | 0.382431 | 0.384047 |
| Continued training with actual sequence inputs | 0.382437 | 0.383656 |

Actual sequence inputs gained 0.000006 over the category-shuffled control on all feeds (95% buyer bootstrap −0.000329 to +0.000355) and lost 0.000391 on the later feeds (−0.000990 to +0.000216). The early-selected 12.5% real-input model share with the strict gradient ensemble scored 0.386383 and 0.387542, with respective changes of +0.000883 and −0.000111. The historical ensemble selected a zero share. [Official scores, paired intervals and parquet receipt](results.json)

The cached `trajectory-submission.parquet` contains the standalone sequence-augmented FDX (0.382437 all, 0.383656 late). The separate `experimental-strict-gradient-trajectory-early.parquet` contains 87.5% of the strict gradient ensemble and 12.5% of that FDX (0.386383 all, 0.387542 late). Its share was chosen on the 2,052 earlier buyer-separated feeds. This experimental export preserves the original late-wave result and the comparison with the official strict anchor.
