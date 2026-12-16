# kgqa-reasoner · 知识图谱多跳推理系统

> 人工智能课程期末项目｜数学与信息学院（软件学院）软件工程｜谢欣妍 202425220823｜指导教师：王美华 副教授

一个**可运行、可解释、会拒答**的知识图谱多跳问答（KGQA）系统：在 MetaQA 电影知识图谱上，把
「经典启发式搜索（贪心 / Beam / A* / MCTS）+ 小样本路径特征校准 + 模板检索增强 + 证据门控拒答」
组合成一个统一框架，并提供带推理路径可视化的 Web 演示界面。

---

## 1. 核心结果（MetaQA 测试集，每跳 400 条，固定种子 42）

| 子集 | 最好经典基线（A*） | 本文方法 HARP | 提升 |
|---|---|---|---|
| 1-hop | exact 87.0% / F1 90.0% | exact 87.0% / F1 90.0% | 持平（1 跳本已接近上限） |
| 2-hop | exact 48.2% / F1 50.5% | exact 57.2% / F1 84.7% | **+9.0 / +34.2 个百分点** |
| 3-hop | exact 21.8% / F1 35.1% | exact 51.5% / F1 86.9% | **+29.7 / +51.8 个百分点** |

其他观测：

- 单问只访问 2.6–7.6 条候选路径，3 跳平均 2.0 ms（CPU，无 GPU）。
- 置信度校准误差 ECE = 0.064 / 0.081 / 0.089（1/2/3 跳）。
- 阈值拒答可把 3 跳「已作答样本」的准确率从 65.7% 提到 89.0%（此时仍保留 19% 覆盖率）。
- 错因分析：剩余错误约七成是**答案集合边界口径差异**，而非推理链错误。

---

## 2. 快速开始

```bash
# 1) 安装依赖（CPU 环境即可，无需 GPU）
pip install -r requirements.txt

# 2) 下载数据（约 5 MB 知识图谱 + 36 MB 问答对）
python scripts/download_data.py

# 3) 启动 Web 演示系统
python app.py            # 浏览器打开 http://127.0.0.1:5000
```

首次启动会自动把 `data/kb.txt` 解析为三元组缓存 `data/kg_triples.pkl`（约 4 s）。

单页界面支持手输问题、切换七种推理模式、查看推理路径与候选路径对比表。打开
`http://127.0.0.1:5000/?demo=1` 会按固定顺序自动演示 5 个问题（1/2/3 跳各一、一个多答案长链、一个证据不足触发拒答），
用于录制 1 分钟演示视频。

### 完整复现流程（约 6 分钟，CPU）

```bash
python scripts/build_index.py        --train-per-hop 4000   # 模板检索索引
python scripts/train_calibrator.py   --per-hop 1200         # 13 维特征校准器
python scripts/ga_tune.py            --gens 20 --pop 14     # 遗传算法联合调参
python -m src.evaluate --all --limit 400 --use-ga --dump-records --tag final
python scripts/analyze.py            --limit 300            # 拒答阈值扫描 + 错因归类
python scripts/make_figures.py                              # 论文图表
python scripts/build_paper.py                               # 生成论文 docx
```

---

## 3. 代码结构

```
kgqa-reasoner/
├── app.py                      # Flask 演示服务（/、/api/ask、/api/examples、/api/stats）
├── web/
│   ├── templates/index.html    # 单页前端
│   └── static/{style.css,app.js}
├── src/
│   ├── kg.py                   # 知识图谱加载、正反向邻接表、数据读取
│   ├── parser.py               # 实体链接、关系线索 IDF 打分、类型约束路径枚举、启发式评分
│   ├── reasoner.py             # 四种搜索策略：greedy / beam / astar / mcts
│   ├── calibrate.py            # 13 维路径特征、Logistic 校准器、温度缩放、弱监督标签
│   ├── retrieval.py            # 模板归一化与「模板→有效链」检索
│   ├── pipeline.py             # 融合重排 + 证据门控 + 拒答（HARP 主流程）
│   └── evaluate.py             # 评测：exact / F1 / hit95 / coverage / ECE / 时延
├── scripts/
│   ├── download_data.py        # 数据下载与校验
│   ├── build_index.py          # 构建模板检索索引
│   ├── train_calibrator.py     # 训练特征校准器
│   ├── ga_tune.py              # 遗传算法调参（12 维）
│   ├── analyze.py              # 覆盖率—准确率扫描、幻觉率、错因归类
│   ├── make_figures.py         # 论文全部图表
│   ├── build_paper.py          # 论文 docx 排版（含封面与三线表）
│   ├── smoke_app.py            # 接口冒烟测试
│   ├── docx_kit.py             # docx 排版工具（三线表/题注/中文字体）
│   └── convert_pdf.ps1         # docx → PDF（WPS COM，Windows）
├── data/                       # kb.txt + 1-hop / 2-hop / 3-hop 问答数据
├── checkpoints/                # calibrator.npz、template_index.json、ga_best.json
├── results/                    # 评测 JSON、GA 曲线、阈值扫描、错因统计
├── figures/                    # 论文图表 PNG
└── requirements.txt
```

---

## 4. 方法要点

1. **实体链接**：优先使用问句方括号标注，退化为实体词典最长 n-gram 匹配（2-hop 测试集 14 872 条全命中）。
2. **线索打分**：9 种关系各配线索词表，按 IDF 加权归一化，同时记录线索出现位置。
3. **路径枚举**：用值域类型签名约束，把 18³ 的关系序列空间压缩到平均 6.6（2 跳）/ 9.9（3 跳）条合法链。
4. **混合搜索**：贪心链、Beam(8)、A*(f = −score − h)、MCTS(PUCT, 100 次模拟) 共享同一状态与评分。
5. **特征校准**：13 维可解释特征 + L2 Logistic 回归，弱监督标签为「执行结果的集合级 F1 ≥ 0.95」，温度缩放得置信度。
6. **检索增强**：把训练集「问题模板→有效链」做成索引，融合 `score = (1−λ)·p_calib + λ·p_retr`。
7. **拒答**：线索覆盖率 θ、置信度 τ、答案规模上限三道门，把「不知道」作为显式输出。
8. **GA 调参**：12 维实数基因（9 个关系权重 + λ + τ + θ），锦标赛选择 + 均匀交叉 + 高斯变异。

---

## 5. 数据来源

- 知识图谱与问答对：MetaQA（WikiMovies 抽取），镜像下载地址见 `scripts/download_data.py`，
  上游工程为 https://github.com/yuyuz/MetaQA ，论文见 Zhang et al., AAAI 2018。
- 规模：134 741 条三元组 / 43 234 个实体 / 9 种关系；问答对 1-hop 96 106、2-hop 118 980、3-hop 114 196（训练集）。

---

## 6. 上传到 GitHub（提交前必须做的一步）

本机当前未安装 Git，二选一即可：

**方式 A：装 Git 后用命令行（推荐，便于后续更新）**

```bash
# 1) 安装 Git for Windows（https://git-scm.com/download/win），然后在项目目录：
git init
git add -A
git commit -m "feat: KGQA 多跳推理系统 HARP"
git branch -M main
git remote add origin https://github.com/<你的用户名>/kgqa-reasoner.git
git push -u origin main
```

> 仓库先在 GitHub 网页端新建（空仓库、不要勾选 README），再把上面 `<你的用户名>` 换成自己的。
> 数据文件较大（约 78 MB），若 push 缓慢，可先按 `.gitignore` 排除 `data/`，并在仓库说明里提示
> 运行 `python scripts/download_data.py` 获取。

**方式 B：网页上传**：GitHub 新建仓库 → `Add file → Upload files` → 把 `kgqa-reasoner` 里的文件拖进去
（单文件上限 25 MB，`data/` 里的 `qa_train.txt` 超过限制，需按方式 A 或用 Git LFS）。

上传完成后，把论文封面里的 `Github 网址` 改成真实地址（当前为占位 `https://github.com/xxx/kgqa-reasoner`）。

---

## 7. 说明与限制

- 1 跳与多跳共用一个校准器，导致 1 跳上校准反而有害（87.0% → 83.0%），改进方向见论文 5.2 节。
- 模板检索依赖训练集模板覆盖度，在模板自由度更高的数据集（WebQSP、CWQ）上需替换为软检索。
- 未引入大模型语义引导，也未组织人工评估；论文中以「典型案例错因分析 + 可视化系统」替代。
