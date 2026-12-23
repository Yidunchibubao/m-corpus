# Study 2 · 英语形容词比较级预实验

本地、未公开注册的探索计划。名词实验表明，单看错误减少可能混淆合法竞争和退回原级。因此先检验能否对未见比较级的词生成合成式，再判断 more 的输入效应。

## 材料

- 主组取 8 个双音节 -ful 词 careful、helpful、cheerful、thoughtful、hopeful、playful、peaceful、graceful。按 [Cambridge English Grammar Today](https://dictionary.cambridge.org/us/grammar/british-grammar/comparison-adjectives-bigger-biggest-more-interesting) 将合成式作为标准英语中非通常的候选，不宣称所有方言都绝对禁止。仅代表这一词尾家族。
- 双形式对照 clever、pleasant、gentle、polite。根据 [British Council](https://learnenglish.britishcouncil.org/free-resources/grammar/a1-a2/comparative-adjectives?page=1) 和[补充说明](https://learnenglish.britishcouncil.org/free-resources/grammar/english-grammar-reference/comparative-superlative-adjectives?page=0) 不把这组的合成式算作错误。另设只学原级的规则迁移词 strong、tall、kind、calm。组间音系、拼写、频次并未完全匹配，只在同一词的不同学习历史间做主要比较。
- 自然语料来自本地 BabyLM 清洗池。筛除实验词族，混入基于系动词框架生成的语义训练样本，注明比例。M 含人物、谓词、属性概念和原级或比较关系，不含拼写、构式实现或分组。两种比较级都用同一个关系标签。无显性标准项的比较解读由 M 提供。
- 采用 4 层字符模型、标准交叉熵和三个新种子 503、547、593。每词 16 个基础训练框架，分别留出人物和系动词，各 8 个语境。比较级请求和原级请求只变关系标签。对原级、合成式、more 加原级均评分到句点，另计算 more 加空格的概率和给定词干后的后缀代价。自由生成按句首后模型首个形容词或 more 加下一词判定，另存原始生成。

## 决策

先做三种子共同起点，基础原级暴露 32 次。工作性通过条件为主组原级正确率至少 75%，主组合成式自由生成至少 15%，至少四个目标词出现合成式，规则迁移组合成式至少 40%，有比较级训练的背景合成组与分析组正确率各至少 75%。均按三种子、词项、语境等权汇总。若不通过，仅作诊断，不把后续干预作为确认性证据。保留全部词。如果需要调整，记录新计划及变化，不改原始阈值。

起点通过后延续基座优化器。每个种子做四次词项轮换，P 追加 16 次 more 加原级，E 追加 16 次原级，两个 B 不加额外样本。各组另有 16 次原级维持，交替呈现，最后一次为原级。X 分支与 P 英文完全相同，仅在焦点词追加期一半框架中对调原级和比较关系标签。双形式组也轮换，规则迁移词只接受共同原级练习。256 步干预后即时及 128 步纯背景后评估。主测是延迟后 8 个 -ful 词在未见语境的平均。报告各时间点和词项、种子差异。

S 为给定比较意义和相同英文前缀时合成式加句点的负对数概率。P−B、P−E 为正且 P 合成式生成率低于两者才算抑制。E−B 为正符合普通词频抑制。若要认为语义提供额外抑制，还要求 P−X 为正、P 合成率低于 X、正确 more 短语和两次都对的比例更高。原级正确率下降不超过 5 个百分点且其代价增加不超过 0.20 nat 作为描述性保留标准。检查基础组是否有足够机会产生合成式，另看双形式词是否也被压低。无论结果如何均不据三种子宣称统计等效、机制唯一或直接推广到人类。
