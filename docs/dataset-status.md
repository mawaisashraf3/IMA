# Dataset execution register

The original manuscript lists four experimental datasets. The model in this project uses its own common-grid protocol. The tables and graphs in this repository refer to the common-grid protocol.

| Dataset | Data and execution status | Remaining work |
| --- | --- | --- |
| TuSimple | Native `h_samples` and horizontal coordinates. Executed the 8/4/4 and 48/16/24 frame protocols. The expanded 72-epoch protocol uses 80/24/36 frames, with the holdout sampled from the official test labels. The expanded sample uses the `dotblue/TuSimple` mirror at revision `06f7204c1deaa2326d28469881efa9d2d222b4c9` and records unavailable indices. | Full dataset and official challenge evaluator. The reported protocols have separate acquisition partitions. |
| BDD100K | Native lane polylines from the `dronefreak/BDD100K` mirror. Executed 32/12/12 and 56/18/18 frame protocols. Validation and test use mutually disjoint acquisition groups from publicly labelled validation data. | Entire official training partition and native lane-marking evaluation. Public test images alone do not provide lane labels. |
| CULane | Native lists and corrected coordinate annotations. The Kaggle mirror returned individual files such as train/test lists and a corrected annotation, but repeated timeouts on signed archive/object requests blocked an independently partitioned image-and-label sample. The official Google Drive endpoint also timed out. A file-level subset script and native local adapter are provided. | Supply a completed local archive or a reachable file mirror. Run and retain independent train, validation and test partitions. |
| FoggyLane | Published real-fog corpus. The author paper and its bibliographic record were available. A verified frame archive, native split records and density metadata were not located. A manifest adapter accepts supplied polylines or coordinate files. | Obtain the author's image, label and acquisition files, confirm distribution terms, and run train/validation/test with real-fog strata. |

Sources

- [TuSimple benchmark and ground truth](https://github.com/TuSimple/tusimple-benchmark/issues/3)
- [CULane benchmark downloads and conventions](https://xingangpan.github.io/projects/CULane.html)
- [BDD100K annotation format](https://github.com/bdd100k/bdd100k/blob/master/doc/source/format.rst)
- [FoggyLane source paper](https://doi.org/10.1016/j.aap.2026.108861)
