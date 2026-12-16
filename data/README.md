# 数据集目录

本目录里的 MetaQA 语料（知识图谱 `kb.txt`、各跳 `qa_train/dev/test.txt`）体积约 70 MB，
不纳入版本管理。首次运行前执行：

```bash
python scripts/download_data.py
```

脚本会从 Hugging Face 镜像下载 `camazlucas/MetaQA`，落地为：

```
data/kb.txt
data/1-hop/qa_train.txt  qa_dev.txt  qa_test.txt
data/2-hop/...
data/3-hop/...
```

已存在文件会跳过。规模参考：知识图谱 134 741 条三元组、43 234 个实体、9 种关系；
问答 1 跳 train 96 106 / dev 9 992 / test 9 947，2 跳 118 980 / 14 872 / 14 872，
3 跳 114 196 / 14 274 / 14 274。
