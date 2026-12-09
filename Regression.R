library(readxl)
library(dplyr)
library(car)
library(broom)

##################################################
# 1. 读取 Excel 数据
##################################################

file_path <- "E:/EEG-pain-datasets/eyes-closed/返修/VAS-LME-common.xlsx"

df <- read_excel(file_path)

# 清理列名空格
names(df) <- trimws(names(df))

##################################################
# 2. 定义全部35项微状态指标
##################################################

parameters <- c(
    
    # Microstate C
    "C_dur", "C_occ", "C_cov",
    
    # Microstate D
    "D_dur", "D_occ", "D_cov",
    
    # 其他微状态 Duration
    "A_dur", "B_dur", "E_dur",
    
    # 其他微状态 Occurrence
    "A_occ", "B_occ", "E_occ",
    
    # 其他微状态 Coverage
    "A_cov", "B_cov", "E_cov",
    
    # 20种转换概率
    paste0("TP", 1:20)
)

# 确认指标数量为35
stopifnot(length(parameters) == 35)
stopifnot(!anyDuplicated(parameters))

##################################################
# 3. 检查数据列是否完整
##################################################

required_vars <- c(
    "SubjectID", "VAS", "Age", "Sex",
    "MQS", "BDI", "Study",
    parameters
)

missing_vars <- setdiff(required_vars, names(df))

if (length(missing_vars) > 0) {
    stop(
        paste(
            "Missing columns:",
            paste(missing_vars, collapse = ", ")
        )
    )
}

##################################################
# 4. 设置因子变量
##################################################

df$SubjectID <- factor(df$SubjectID)

df$Sex <- factor(
    trimws(df$Sex),
    levels = c("m", "f")
)

df$Study <- factor(
    trimws(df$Study),
    levels = c("JP", "NP", "CBP", "CWP")
)

# 检查因子变量
table(df$Sex, useNA = "ifany")
table(df$Study, useNA = "ifany")

##################################################
# 5. 将连续变量及35项指标转换为数值型
##################################################

num_vars <- c(
    "VAS", "Age", "MQS", "BDI",
    parameters
)

df[num_vars] <- lapply(df[num_vars], function(x) {
    
    x <- trimws(as.character(x))
    
    as.numeric(x)
})

##################################################
# 6. 标准化连续自变量
##################################################

df <- df %>%
    mutate(
        VAS_z = as.numeric(scale(VAS)),
        Age_z = as.numeric(scale(Age)),
        MQS_z = as.numeric(scale(MQS)),
        BDI_z = as.numeric(scale(BDI))
    )

##################################################
# 7. 批量拟合35个线性回归模型
##################################################

models <- setNames(
    
    lapply(parameters, function(param) {
        
        formula_model <- reformulate(
            termlabels = c(
                "VAS_z",
                "Age_z",
                "Sex",
                "MQS_z",
                "BDI_z",
                "Study"
            ),
            response = param
        )
        
        lm(
            formula_model,
            data = df,
            na.action = na.omit
        )
        
    }),
    
    parameters
)

# 确认模型数量
length(models)

# 查看C Duration模型
summary(models[["C_dur"]])

##################################################
# 8. 检查多重共线性
##################################################

vif(models[["C_dur"]])

##################################################
# 9. 提取全部35项VAS回归结果
##################################################

vas_results <- lapply(
    models,
    broom::tidy,
    conf.int = TRUE,
    conf.level = 0.95
) %>%
    bind_rows(.id = "Parameter") %>%
    filter(term == "VAS_z") %>%
    ungroup()

# 添加每个模型的有效样本量及残差自由度
vas_results$N <- sapply(
    models[vas_results$Parameter],
    nobs
)

vas_results$DF <- sapply(
    models[vas_results$Parameter],
    df.residual
)

# 确认提取了完整的35项检验
stopifnot(nrow(vas_results) == 35)

# 确认所有p值均有效
stopifnot(all(is.finite(vas_results$p.value)))

##################################################
# 10. 对全部35项VAS检验统一进行Holm校正
##################################################

vas_results <- vas_results %>%
    mutate(
        
        P_Holm = p.adjust(
            p.value,
            method = "holm"
        ),
        
        Significance = case_when(
            P_Holm < 0.001 ~ "***",
            P_Holm < 0.01  ~ "**",
            P_Holm < 0.05  ~ "*",
            TRUE          ~ "NS"
        )
        
    )

##################################################
# 11. 整理最终输出结果
##################################################

vas_results <- vas_results %>%
    select(
        Parameter,
        term,
        N,
        DF,
        estimate,
        std.error,
        statistic,
        conf.low,
        conf.high,
        p.value,
        P_Holm,
        Significance
    )

# 显示全部35项结果
print(vas_results, n = Inf, width = Inf)

##################################################
# 12. 单独提取Holm校正后显著的指标
##################################################

significant_results <- vas_results %>%
    filter(P_Holm < 0.05) %>%
    arrange(P_Holm)

print(significant_results, n = Inf, width = Inf)

# 显著指标数量
cat(
    "\nNumber of significant associations:",
    nrow(significant_results),
    "/ 35\n"
)

##################################################
# 13. 按校正后的p值从小到大排列
##################################################

vas_results_sorted <- vas_results %>%
    arrange(P_Holm)

print(vas_results_sorted, n = Inf, width = Inf)