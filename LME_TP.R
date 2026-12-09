library(tidyverse)
library(readxl)   
library(lme4)
library(lmerTest)
library(emmeans)

# 1. 读入数据
dat <- read_excel("LME_协变量\\LME_TP.xlsx", sheet = "Sheet1")

# 2. 数据清洗与格式转换 (非常关键，防止报错)
dat <- dat %>%
  mutate(
    Subject = factor(Subject),
    # 确保 Group 的顺序是我们想要的 (Control -> Severe)
    Group   = factor(Group, levels = c("Control", "Mild", "Moderate", "Severe")),
    # 构建 Transition 因子 (例如 "A->B")
    Transition = interaction(From, To, sep="->"),
    
    # 协变量转换
    Sex     = factor(Sex),
    Age     = as.numeric(Age),
    BDI     = as.numeric(BDI),
    
    # 转换概率数值化
    P       = as.numeric(P)
  )

# 3. Logit 变换 (处理 0-1 边界问题)
eps <- 1e-6
dat$P_adj <- pmin(pmax(dat$P, eps), 1 - eps)
dat$P_logit <- qlogis(dat$P_adj)

# 4. 建立线性混合模型 (LME)
m_tp <- lmer(
  P_logit ~ Group * Transition + Age + Sex + BDI + (1 | Subject),
  data = dat
)


# 5. 查看整体统计结果
print("=== ANOVA Table (Type III) ===")
print(anova(m_tp, type = 3))

# 6. 事后检验 (Post-hoc Analysis)
print("=== Post-hoc Contrasts ===")
posthoc <- emmeans(m_tp, ~ Group | Transition, type = "response")
# 7. 成对比较
pairs_result <- pairs(posthoc, adjust = "holm") 
# 筛选出显著的结果 (P < 0.05) 进行查看
result_df <- as.data.frame(pairs_result)
sig_results <- result_df %>% filter(p.value < 0.05)
print(sig_results)
