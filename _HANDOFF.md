# 交接文档 · 全书完成记录

> 这本书**已经全部写完并通过验证**。本文件不再是「请继续写」的指令，
> 而是「这本书是怎么造的、怎么复核、哪些东西要小心」的记录。
>
> 如果你要**改**某一章：先读 `_SPEC-章节写作规范.md`，再改对应的
> `_NN_p1..p5.md` 分片，然后跑 `_assemble_NN.py` 重新装配，最后跑三连验证。

---

## 0. 三十秒看懂现状

中文自学手册《机器人视觉标定与三维感知 · 自学手册》，目录 `handeye-book/`。

```
章节 md 文件（正文，交付物）      34 个（27 章 + A1..A6 共 6 个附录 + README）
总行数                            88,908
总字节                            3,849,680（约 3.7 MB）
围栏（```）总数                    8,604（偶数，全部闭合）
正文里的 $ / @@ 残留               0 / 0
内部 md 链接坏链                   0
```

**Part 结构与章号：**

```
Part 0  附录 A1–A6   相机模型 / 图像处理 / 非线性优化 / 概率噪声 / 点云拟合 / 工程工具链
Part 1  第 01–04     线代底座、旋转三写法、坐标系与位姿
Part 2  第 05–12     手眼标定（建立、两条路线、平移、可辨识性、经典解法、验收、前沿）
Part 3  第 13–18     双目标定、对极几何、立体匹配、深度精度、结构光/ToF、SLAM 与 SfM
Part 4  第 19–22     四个项目：单目标定 / 手眼标定 / 双目深度相机 / 视觉引导抓取
Part 5  第 23–27     张正友重讲、畸变与非线性优化、练习册、公式速查、术语与文献地图
```

---

## 1. 验证三连（每次改动后都跑）

```powershell
# 先 cd 到本书目录（也就是本文件所在目录），下面所有命令都以它为根
$b = (Get-Location).Path
$env:PYTHONIOENCODING='utf-8'; $env:PYTHONUTF8='1'
$py = 'python'

# 1) 单章细检：围栏闭合、H1 唯一、NN.x 连续、小算题数、停想编号、页脚、$ / @@ / LaTeX
& $py "$b\_detail_check.py" "$b\22-项目四-视觉引导抓取.md"

# 2) 抠出章内最后一个 ```python 围栏，重跑，与「跑完你应该看到的数」逐行比对
& $py "$b\_extract_check.py" "$b\22-项目四-视觉引导抓取.md" --skip-timing
#    期望：[STDOUT-MATCH] 正文输出与实际输出逐行一致，共 119 行

# 3) 全书结构体检（34 个 md，坏链 / 占位符 / 前缀连续性）
& $py "$b\_sweep.py"
#    期望：有问题：无

# 4) 全书终检（链接可达性 + 规模统计 + 正文 $ / @@）
& $py "$b\_final_check.py"
#    期望：[OK] 全书终检通过

# 5) 正文里的 ASCII 双引号（规范要求中文用「」）
& $py "$b\_qcheck.py" "$b\_22_p2.md"
```

**以下章节的定心值已逐行核对通过（`[STDOUT-MATCH]`）：**

```
第 21 章  _ch21.py  757 行  75 条 assert  种子 20261232  stdout 137 行
第 22 章  _ch22.py  803 行  64 条 assert  种子 20261233  stdout 119 行
```

其余章节的脚本（`01`–`20`、`23`–`27`、`A1`–`A6`）已嵌入各自的 md 正文，
用 `_extract_check.py <章节.md>` 都能抠出来重跑。

---

## 2. 目录里的文件分两类

### 交付物（不要删）

```
README.md                 全书总目录与读法
01-…md … 27-…md           27 章正文
A1-…md … A6-…md           6 个附录
```

### 工具与素材（`_` 开头，可留可删）

```
_SPEC-章节写作规范.md      硬规范（格式、断言、占位符规则）
_HANDOFF.md               本文件
_sweep.py                 全书结构体检
_detail_check.py          单章细检
_extract_check.py         抠脚本 → 重跑 → 逐行比对 stdout
_final_check.py           全书链接与规模终检
_qcheck.py                正文 ASCII 双引号检查

_assemble_20/21/22.py     把 _NN_p1..p5.md 分片 + 脚本 + stdout 装配成章节 md
_assemble_A3/A4/A5/A6.py  同上（附录章）

_ch20.py  _ch20_out.txt  _20_p1..p5.md
_ch21.py  _ch21_out.txt  _21_p1..p5.md
_ch22.py  _ch22_out.txt  _22_p1..p5.md
_chA5.py  _chA5_out.txt  _A5_p1..p4.md
_chA6.py  _chA6_out.txt  _A6_p1..p5.md
_run_ch21.py  _run_ch22.py   跑脚本并落盘 stdout 的运行器
```

**改一章的正确顺序：**

```
改 _NN_pN.md  →  python _assemble_NN.py  →  _detail_check / _extract_check / _sweep / _final_check
```

**不要直接改章节 md 的正文段落**（会被下次装配覆盖）。只改分片。

---

## 3. 全书固定的写作规则（摘录自 `_SPEC-章节写作规范.md`）

```
1) 公式一律放 ``` 代码块。不许 LaTeX、不许 $...$。
   终检要求：正文 $ = 0、反斜杠 = 0、@@ = 0、围栏数为偶。
2) 中文引号用「」。markdown 正文里不要出现 ASCII 双引号。
   （代码块内部可以，因为那是 Python 字符串。）
3) 小算题格式：
       ### [小算题] NN.N
       <details><summary>答案（点开）</summary>
       ……（含 ``` 代码块的推演）……
       </details>
4) 停下来想一下 #N 必须从 1 连续编号。
   回指时【不要】再写「停下来想一下 #N」字面量，否则会被重复计数。
5) 每章最后一节是自证实验，含两个占位符：
       @@CHNNSCRIPT@@  ← 放在 ```python 围栏里
       @@CHNNSTDOUT@@  ← 放在普通 ``` 围栏里
   含 STDOUT 的那一小节标题必须含字面量「跑完你应该看到的数」，
   因为 _extract_check.py 靠这串字定位要比对的输出块。
6) 页脚三件套：
       **上一章**：[…](NN-….md)
       **下一章**：[…](NN-….md)
       > **补写进度**：……
7) §4 纪律：「不要给现成的 AX=XB 求解器」只针对【第 06–12 章】；
   项目章（19–22）【可以】给完整流水线。
   但项目章必须：失败要留痕迹（有一节专门讲「本章写错又被脚本打回的地方」）、
   至少有一个反例/陷阱、且该反例由【反向断言】兜住。
```

---

## 4. 环境与踩过的坑

```
Python    C:\ProgramData\Anaconda3\python.exe（3.14.6）
          numpy 2.4.6；scipy / open3d / matplotlib 有，cv2 无
          运行前设 $env:PYTHONIOENCODING='utf-8'; $env:PYTHONUTF8='1'
PowerShell 5.1
```

```
1) PS 5.1 的 Get-Content 会把 UTF-8 当 GBK 解码 → 一律用 read / grep 工具，
   或 [System.IO.File]::ReadAllText($f, [System.Text.Encoding]::UTF8)
2) `*>` 重定向到文件在 PS 5.1 里是 UTF-16LE，读回要用 Unicode 编码。
   所以运行器用 Python 自己写文件（见 _run_ch22.py）。
3) 一个 md 里可能有多个 ```python 围栏 → _extract_check.py 取【最后一个】。
   同理，含 STDOUT 的围栏必须是【普通 ``` 】，
   写成 ```text 会让 _extract_check.py 定位不到（踩过）。
4) numpy 2.x 删除了 ndarray.ptp() → 必须写 np.ptp(arr)。
5) 长中文脚本不要在 pwsh -c "..." 里写，PS 会吃掉引号 → 先 write 一个 .py 再执行。
6) PS 双引号 here-string @"..."@ 里反引号是转义符，
   所以别在里面跑含 ``` 的 Python。
7) edit 的 old_string 必须唯一；apply_patch 有时代码块里的上下文会匹配到别处，
   改完必须 grep 复查。
8) 「平均降噪 sqrt(N)」只对【线性无偏】估计成立。
   分位数、聚类、分割、min/max 都不享受（第 22 章 §22.12.4 有完整教训）。
9) 机器人/相机的「重复定位精度 ±x mm」通常指【单轴】，
   空间合成要乘 sqrt(3)。第 22 章 §22.10.4 用这个坑换来了一个真实的教学点。
10) 别一次开 8 个子代理（合并计费，曾把额度烧完）。
```

---

## 5. 第 22 章的定心值（供快速回归）

```
[1]  深度噪声 0.7915 mm；夹爪 62.0 mm；重复定位 0.6 mm
[2]  点云 9032（桌面 5290 / 物体 3742）；噪声 median 0.7512 / max 0.9422 mm
[3]  法向偏差 0.0021 度；偏移 0.0035 mm；内点 58.93%；RMS 0.7725 mm
[4]  去桌面剩 3709，聚出 3 簇；最小纯度 99.88%
[5]  抓取点最大误差 0.513 mm；C 的合拢方向误差 0.000 度
[6]  六个数字报表（见 §22.9）
[7]  反解 X 位置误差 5.690e-17 m；错写顺序位置偏 0.1746 m / 旋转 3.36 度
[8]  感知 0.5255 / 标定 4.7070 / 执行 1.2525 / 叠加 5.1018 mm
[9]  40/40 整次成功；单点 RMS 4.7495 / max 7.0830 mm；5 mm 门限下达标 60.00%
[10] 失败一 178.3 mm / 失败二 62.9 mm / 失败三 12.57–30.57 mm
[11] 沿正确方向 50.62 mm 可抓，转 90 度 101.07 mm 抓不住（2.0 倍）
[12] 贴合时 2 个簇（错），留 60 mm 间隙 3 个簇（对）
[13] 12 项复检全部通过；共 64 条 assert
```

---

## 6. 关于「换模型 / 上下文」

- 公司模型（provider `jiantoushuzi`，`openai-completions`，`http://172.16.56.10:8004/v1`）
  已配在 `C:\Users\华为\.dsh\profiles\desktop\cordis.patch.yml`。
- 想在模型条目下加 `contextWindow: 262144` / `maxTokens: 8192`，
  见该 yml 的 `models:` 段（需用户明确要求才改）。
- **一章一会话**是省额度最有效的手段。单章工作集约 60–90k token。
