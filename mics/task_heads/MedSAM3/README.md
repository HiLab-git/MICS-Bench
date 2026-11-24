# MedSAM3 source and license terms

This directory contains inference files from [MedSAM3](https://github.com/Joey-S-Liu/MedSAM3/tree/84f43118b5b67b50abad81d7c946681ebb97dcda).

- **MedSAM3.** The source package lists the Apache Software License without specifying a version. The LoRA weights are licensed under Apache-2.0. [Source package metadata](https://github.com/Joey-S-Liu/MedSAM3/blob/84f43118b5b67b50abad81d7c946681ebb97dcda/setup.py#L25) · [LoRA model card](https://huggingface.co/lal-Joey/MedSAM3_v1)
- **SAM3.** The code in `sam3/` follows the bundled [SAM License](sam3/LICENSE). [Official SAM3 repository](https://github.com/facebookresearch/sam3)

Please cite the following papers when using these models.

```bibtex
@misc{liu2025medsam3delvingsegmentmedical,
  title         = {{MedSAM3}: Delving into Segment Anything with Medical Concepts},
  author        = {Liu, Anglin and Cao, Xu R. and Shen, Yifan and Lu, Yi and
                   Li, Xiang and Chen, Qianqian and Chen, Jintai},
  year          = {2025},
  eprint        = {2511.19046},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2511.19046}
}

@inproceedings{kirillov2023segany,
  title         = {Segment Anything},
  author        = {Kirillov, Alexander and Mintun, Eric and Ravi, Nikhila and
                   Mao, Hanzi and Rolland, Chloe and Gustafson, Laura and
                   Xiao, Tete and Whitehead, Spencer and Berg, Alexander C. and
                   Lo, Wan-Yen and Doll{\'a}r, Piotr and Girshick, Ross},
  booktitle     = {Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)},
  year          = {2023},
  pages         = {4015--4026},
  url           = {https://openaccess.thecvf.com/content/ICCV2023/html/Kirillov_Segment_Anything_ICCV_2023_paper.html}
}

@inproceedings{carion2026sam3segmentconcepts,
  title         = {{SAM} 3: Segment Anything with Concepts},
  author        = {Carion, Nicolas and Gustafson, Laura and Hu, Yuan-Ting and
                   Debnath, Shoubhik and Hu, Ronghang and Suris Coll-Vinent, Didac and
                   Ryali, Chaitanya and Alwala, Kalyan Vasudev and Khedr, Haitham and
                   Huang, Andrew and Lei, Jie and Ma, Tengyu and Guo, Baishan and
                   Kalla, Arpit and Marks, Markus and Greer, Joseph and Wang, Meng and
                   Sun, Peize and R{\"a}dle, Roman and Afouras, Triantafyllos and
                   Mavroudi, Effrosyni and Xu, Katherine and Wu, Tsung-Han and
                   Zhou, Yu and Momeni, Liliane and Hazra, Rishi and Ding, Shuangrui and
                   Vaze, Sagar and Porcher, Francois and Li, Feng and Li, Siyuan and
                   Kamath, Aishwarya and Cheng, Ho Kei and Doll{\'a}r, Piotr and
                   Ravi, Nikhila and Saenko, Kate and Zhang, Pengchuan and
                   Feichtenhofer, Christoph},
  booktitle     = {International Conference on Learning Representations (ICLR)},
  year          = {2026},
  url           = {https://proceedings.iclr.cc/paper_files/paper/2026/hash/e0982cbc81401df3430ee1ff780dc7a2-Abstract-Conference.html}
}
```
