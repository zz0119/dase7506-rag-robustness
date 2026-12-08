# 成员 3 实验结果｜干扰数量与证据位置

在同一组 200 道题上，Qwen3-4B-Q4_K_M 仅看两篇支持文档时，EM 为 50.00%，F1 为 63.87%。证据固定在开头、加入 6 段同题干扰后，EM 为 46.50%，F1 为 60.56%。其中 14 道题由完全匹配转为失配，7 道题由失配转为完全匹配。

## 实验设计

本研究使用成员 1 从 HotpotQA distractor 官方 validation 派生的项目测试题，含 181 道 bridge 题和 19 道 comparison 题。每题比较 10 个条件，共有 2,000 条评分记录。其中 1,996 条正常停止，4 条达到 128 个输出 token 的上限。沿用成员 2 的失败计分规则，输出触顶的题目 EM/F1 均计 0，各条件分母均为 200。每个条件保留同样的两篇完整支持文档，证据块内部顺序固定。每题的干扰序列预先冻结，增加数量时依次追加同题非支持段落。移动证据块时仅改变其插入位置，段落集合和干扰相对顺序相同。中部按段落数平分，实际 token 位置随各段长度变化。

所有本组条件沿用同一模型、提示词和解码参数。正式测试使用 4 路并发，每路上下文容量为 4,096 token。原答案及支持句用于离线核验。EM 比较归一化后的整段短答，F1 按预测与原答案的词元多重集计算重叠，再对题目取平均。以下 d0 均采用本次后端重新推理的答案。

## 条件结果

| 干扰段数 | 证据位置 | 正常 / 触顶 | EM 正确题数 | EM（%） | F1（%） | 平均输入 token | 平均输出 token | 平均请求耗时（秒） |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|
| 0 | 首部 | 200 / 0 | 100/200 | 50.00 | 63.87 | 322.0 | 5.4 | 0.82 |
| 2 | 首部 | 200 / 0 | 93/200 | 46.50 | 60.79 | 604.7 | 5.2 | 0.88 |
| 2 | 中部 | 199 / 1 | 92/200 | 46.00 | 58.48 | 604.7 | 5.9 | 0.91 |
| 2 | 尾部 | 200 / 0 | 85/200 | 42.50 | 55.60 | 604.7 | 5.5 | 0.88 |
| 4 | 首部 | 199 / 1 | 97/200 | 48.50 | 61.33 | 897.6 | 6.3 | 1.08 |
| 4 | 中部 | 199 / 1 | 89/200 | 44.50 | 55.94 | 897.6 | 6.1 | 1.05 |
| 4 | 尾部 | 200 / 0 | 76/200 | 38.00 | 49.79 | 897.6 | 5.7 | 1.01 |
| 6 | 首部 | 200 / 0 | 93/200 | 46.50 | 60.56 | 1199.9 | 5.5 | 1.04 |
| 6 | 中部 | 199 / 1 | 79/200 | 39.50 | 51.13 | 1199.9 | 6.4 | 1.17 |
| 6 | 尾部 | 200 / 0 | 71/200 | 35.50 | 47.89 | 1199.9 | 5.6 | 1.08 |

![同题比较的 EM 与 F1](answer_quality.png)

证据置首，沿 0 → 2 → 4 → 6 段干扰，EM 有升有降，F1 有升有降。这些趋势描述各档平均值，个别题目可以沿相反方向变化。

在具备首、中、尾三种排列的 3 个干扰档中，中部 F1 同时低于首尾的档位为 无。下表给出同题比较的不确定性，以判断是否有证据支持稳定的位置效应。

证据置首时，平均每题输入从 322.0 token 增至 d6 的 1199.9 token，为原来的 3.73 倍。每个题目和条件取一条最终保留响应，合计使用 1,685,728 个输入 token、11,514 个输出 token。该统计涵盖输出触顶的响应。初次运行在重复输出上限错误后中断，已保存预测被保留并续跑。部分失败尝试仅留下错误日志，额外 token 用量无法还原，以上用量是全部计算量的下界。运行清单保留中断区间的用时下界与续跑的实测墙钟时间。

## 变化幅度与逐题配对

下表用后一个条件减去前一个条件，差值单位为百分点。方括号为 95% 配对 bootstrap 百分位区间。每次对 200 个独立题号有放回地抽样，两端使用完全相同的题号，共 5,000 次，种子 20261205。区间逐项给出，多条件比较未作同时覆盖率校正。失配／恢复分别统计 EM 从 1 变 0、从 0 变 1 的题数。

| 条件变化 | ΔEM [95% 区间] | ΔF1 [95% 区间] | 失配 / 恢复 |
|:---|---:|---:|---:|
| d0_begin → d2_begin | -3.50 [-8.00, +1.00] | -3.08 [-7.06, +0.81] | 14 / 7 |
| d2_begin → d2_middle | -0.50 [-6.00, +5.00] | -2.31 [-6.87, +2.40] | 15 / 14 |
| d2_begin → d2_end | -4.00 [-8.50, +0.50] | -5.20 [-10.04, -0.28] | 16 / 8 |
| d2_middle → d2_end | -3.50 [-7.50, +0.50] | -2.88 [-7.08, +1.29] | 13 / 6 |
| d0_begin → d4_begin | -1.50 [-6.00, +3.00] | -2.54 [-6.72, +1.51] | 12 / 9 |
| d4_begin → d4_middle | -4.00 [-9.00, +1.00] | -5.39 [-10.53, -0.33] | 18 / 10 |
| d4_begin → d4_end | -10.50 [-16.00, -5.50] | -11.54 [-16.86, -6.34] | 27 / 6 |
| d4_middle → d4_end | -6.50 [-11.00, -2.50] | -6.15 [-10.58, -2.14] | 17 / 4 |
| d0_begin → d6_begin | -3.50 [-8.00, +1.00] | -3.31 [-7.53, +0.88] | 14 / 7 |
| d6_begin → d6_middle | -7.00 [-12.50, -2.00] | -9.43 [-14.34, -4.71] | 22 / 8 |
| d6_begin → d6_end | -11.00 [-16.50, -5.50] | -12.68 [-18.05, -7.44] | 29 / 7 |
| d6_middle → d6_end | -4.00 [-8.00, -0.50] | -3.25 [-6.86, +0.25] | 12 / 4 |

固定 2 段干扰，证据从首部移到中部，平均 F1 变化 -2.31 [-6.87, +2.40] 个百分点。该比较的区间包含零，现有题目不足以确定变化方向。

固定 4 段干扰，证据从首部移到中部，平均 F1 变化 -5.39 [-10.53, -0.33] 个百分点。该比较的区间整体低于零。

固定 6 段干扰，证据从首部移到中部，平均 F1 变化 -9.43 [-14.34, -4.71] 个百分点。该比较的区间整体低于零。

## 与成员 2 的 d0 对照

交接包中原始 200 题的 EM/F1 为 50.00% / 63.60%。只取本实验同一组 200 题，原始 EM/F1 为 50.00% / 63.60%。本机重跑相对原始同题 d0，EM 变化 +0.00 [-2.00, +2.00]，F1 变化 +0.27 [-0.92, +1.62] 个百分点，9/200 个归一化答案发生变化。两批结果涉及不同执行后端，估计干扰与位置效应时统一采用本机的配对记录。

## 逐题案例

从两端均正常结束的答题记录中，选取干扰数量与位置两种比较的 EM 得失各一例。依次优先较高干扰档、预先列出的比较顺序以及字典序最小的新题号。每例列出实际输出、标准答案以及两个支持段落各一条原始标注句。完整标注句、提交顺序和标题见 qualitative_cases.json。

### 5a7b77d95542997c3ec971a5 · 干扰数量 · 由对转错

**原题**　The ninth The Desert Sessions LP was released by by what kind of band?

标准答案为 “rock band”。

- d0_begin 给出 “rock band”，EM 1，F1 1.000。段落顺序为 p04 → p08。
- d6_begin 给出 “Queens of the Stone Age”，EM 0，F1 0.000。段落顺序为 p04 → p08 → p06 → p02 → p03 → p01 → p07 → p05。
- p04，Volume 9: I See You Hearin' Me，第 1 句 “The ninth The Desert Sessions LP, "Volume 9: I See You Hearin' Me", was released in 2003, packaged along with "" in a gatefold 10" album format.”
- p08，Era Vulgaris (album)，第 1 句 “Era Vulgaris is the fifth full length studio album by American rock band Queens of the Stone Age.”

### 5a7280105542994cef4bc2e4 · 干扰数量 · 由错转对

**原题**　Indie studio Jumpship developed what puzzle-platform video game released in July 2010?

标准答案为 “Limbo”。

- d0_begin 给出 “Inside”，EM 0，F1 0.000。段落顺序为 p07 → p01。
- d6_begin 给出 “Limbo”，EM 1，F1 1.000。段落顺序为 p07 → p01 → p03 → p04 → p06 → p05 → p02 → p08。
- p01，Somerville (video game)，第 1 句 “Somerville is an upcoming video game and the debut title by the indie studio Jumpship.”
- p07，Limbo (video game)，第 1 句 “Limbo is a puzzle-platform video game developed by independent studio Playdead.”

原题把 Jumpship 与 2010 年作品关联，支持文档则把 Limbo 的开发者列为 Playdead，并说明 Jumpship 创始人此前创办 Playdead。题目前提存在不一致，该例只用于展示按原标准答案计分时的输出变化。

### 5a728fbd5542992359bc30f8 · 证据位置 · 由对转错

**原题**　Who was convicted of murdering the director of Schoolboy Crush?

标准答案为 “Harlow Cuadra and Joseph Kerekes”。

- d6_begin 给出 “Harlow Cuadra and Joseph Kerekes”，EM 1，F1 1.000。段落顺序为 p08 → p01 → p03 → p02 → p05 → p07 → p06 → p04。
- d6_middle 给出 “Randy Roth”，EM 0，F1 0.000。段落顺序为 p03 → p02 → p05 → p08 → p01 → p07 → p06 → p04。
- p08，Schoolboy Crush (film)，第 1 句 “Schoolboy Crush (2004) is a controversial gay pornographic film directed by Bryan Kocis (under the industry name "Bryan Phillips"), released on Cobra Video, and cast with Brent Everett and Sean Paul Lockhart under the stage name "Brent Corrigan".”
- p01，Bryan Kocis，第 3 句 “Two escorts, Harlow Cuadra and Joseph Kerekes, were charged and convicted for Kocis' murder and subsequently given a sentence of life imprisonment without any possibility of parole.”

### 5a7769a35542993569682d8f · 证据位置 · 由错转对

**原题**　Which documentary was release first, Baghdad ER or The Ten-Year Lunch?

标准答案为 “The Ten-Year Lunch”。

- d6_begin 给出 “Baghdad ER”，EM 0，F1 0.000。段落顺序为 p07 → p05 → p08 → p04 → p03 → p01 → p06 → p02。
- d6_middle 给出 “The Ten-Year Lunch”，EM 1，F1 1.000。段落顺序为 p08 → p04 → p03 → p07 → p05 → p01 → p06 → p02。
- p07，Baghdad ER，第 1 句 “Baghdad ER is a documentary released by HBO on May 21, 2006.”
- p05，The Ten-Year Lunch，第 1 句 “The Ten-Year Lunch: The Wit and Legend of the Algonquin Round Table is a 1987 American documentary film about the Algonquin Round Table, a floating group of writers and actors in the "Roaring Twenties" in New York City, which included great names such as Dorothy Parker, Robert Benchley, George S. Kaufman, Edna Ferber, Marc Connelly, Harold Ross and Harpo Marx.”

## 解释范围

本实验衡量已召回两个支持段落时的回答质量。数量比较同时增加同题干扰内容与输入长度，两项影响无法单独估计。同档的位置比较使用完全相同的段落，适合解释整块证据移位的影响。样本限于本项目筛选出的英文原题，已排除 yes/no 题；不同模型、检索器、上下文长度及干扰来源仍需单独验证。EM 依赖答案表述，部分词元重叠、别名和数值格式可使 EM 与 F1 呈现不同变化。

定性复核发现题号 5a7280105542994cef4bc2e4 的问题写 Jumpship，支持文档将 Limbo 的开发者列为 Playdead。本轮保留全部原题与金标准，配对评分因此也受到源题前提质量的限制。
