# Demo data and licenses

- **Lung masks.** `support_mask.tif` and `query_mask.tif` are 512 × 512 binary TIFF adaptations of the [Shenzhen lung masks](https://www.kaggle.com/datasets/yoctoman/shcxr-lung-mask), published by yoctoman and annotated at Igor Sikorsky Kyiv Polytechnic Institute. The masks are licensed under [CC BY-NC-SA 4.0](LICENSE-masks.txt).
- **Chest radiographs.** `support.tif` and `query_image.tif` come from Shenzhen No. 3 People's Hospital and the U.S. National Library of Medicine. The [provider's sharing terms](https://data.lhncbc.nlm.nih.gov/public/Tuberculosis-Chest-X-ray-Datasets/Shenzhen-Hospital-CXR-Set/NLM-ChinaCXRSet-ReadMe.docx) restrict sharing outside the research group or organization. This includes outputs that display the radiographs.

Please cite [Jaeger et al.](https://doi.org/10.1109/TMI.2013.2284099), [Candemir et al.](https://doi.org/10.1109/TMI.2013.2290491), and [Stirenko et al.](https://doi.org/10.1109/ELNANO.2018.8477564).

```bibtex
@article{jaeger2014automatic,
  author  = {Jaeger, Stefan and Karargyris, Alexandros and Candemir, Sema and
             Folio, Les and Siegelman, Jenifer and Callaghan, Fiona and
             Xue, Zhiyun and Palaniappan, Kannappan and Singh, Rahul K. and
             Antani, Sameer and Thoma, George and Wang, Yi-Xiang and
             Lu, Pu-Xuan and McDonald, Clement J.},
  title   = {Automatic Tuberculosis Screening Using Chest Radiographs},
  journal = {IEEE Transactions on Medical Imaging},
  year    = {2014},
  volume  = {33},
  number  = {2},
  pages   = {233--245},
  doi     = {10.1109/TMI.2013.2284099}
}

@article{candemir2014lung,
  author  = {Candemir, Sema and Jaeger, Stefan and Palaniappan, Kannappan and
             Musco, Jonathan P. and Singh, Rahul K. and Xue, Zhiyun and
             Karargyris, Alexandros and Antani, Sameer and Thoma, George and
             McDonald, Clement J.},
  title   = {Lung Segmentation in Chest Radiographs Using Anatomical Atlases With Nonrigid Registration},
  journal = {IEEE Transactions on Medical Imaging},
  year    = {2014},
  volume  = {33},
  number  = {2},
  pages   = {577--590},
  doi     = {10.1109/TMI.2013.2290491}
}

@inproceedings{stirenko2018chest,
  author    = {Stirenko, Sergii and Kochura, Yuriy and Alienin, Oleg and
               Rokovyi, Oleksandr and Gordienko, Yuri and Gang, Peng and Zeng, Wei},
  title     = {Chest {X-Ray} Analysis of Tuberculosis by Deep Learning with Segmentation and Augmentation},
  booktitle = {2018 IEEE 38th International Conference on Electronics and Nanotechnology (ELNANO)},
  year      = {2018},
  pages     = {422--428},
  doi       = {10.1109/ELNANO.2018.8477564}
}
```
