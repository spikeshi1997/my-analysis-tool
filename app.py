import streamlit as st
import pandas as pd
import numpy as np
import statsmodels.api as sm
from statsmodels.formula.api import ols
from sklearn.utils import resample
import matplotlib.pyplot as plt
from scipy import stats
import platform

# --- 0. 全局配置 ---
st.set_page_config(page_title="自动化实验分析报告生成器 (Pro Max)", layout="wide")


# 绘图风格配置
def configure_plotting_style():
    plt.rcParams['figure.dpi'] = 300
    plt.rcParams['axes.spines.top'] = False
    plt.rcParams['axes.spines.right'] = False

    # 字体适配
    system_name = platform.system()
    if system_name == "Windows":
        plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial']
    elif system_name == "Darwin":  # Mac
        plt.rcParams['font.sans-serif'] = ['Arial Unicode MS', 'PingFang SC']
    else:
        plt.rcParams['font.sans-serif'] = ['WenQuanYi Zen Hei']
    plt.rcParams['axes.unicode_minus'] = False


configure_plotting_style()


# --- 1. 核心算法 ---

def auto_encode(df, col):
    """自动编码分类变量 (0/1)"""
    new_col = f"{col}_Code"
    unique_vals = sorted(df[col].dropna().astype(str).unique())
    mapping = {}

    # 智能关键词匹配
    for v in unique_vals:
        v_str = str(v).lower()
        if any(x == v_str for x in ['0', '0.0']) or any(x in v_str for x in ['low', 'no', 'control', '低', '无']):
            mapping[v] = 0
        elif any(x == v_str for x in ['1', '1.0']) or any(x in v_str for x in ['high', 'yes', 'treat', '高', '有']):
            mapping[v] = 1

    # 兜底逻辑
    if len(mapping) < len(unique_vals) and len(unique_vals) == 2:
        mapping = {unique_vals[0]: 0, unique_vals[1]: 1}
    elif len(mapping) < len(unique_vals):
        mapping = {v: i for i, v in enumerate(unique_vals)}

    df[new_col] = df[col].astype(str).map(mapping)
    return df, mapping


def get_label(mapping, code):
    """反查标签"""
    if not mapping: return "低组" if code == 0 else "高组"
    for k, v in mapping.items():
        if v == code: return str(k)
    return "低组" if code == 0 else "高组"


def calc_stats(arr):
    mean = np.mean(arr)
    se = np.std(arr, ddof=1)
    ll = np.percentile(arr, 2.5)
    ul = np.percentile(arr, 97.5)
    return mean, se, ll, ul


# --- 2. 界面逻辑 ---

st.title("🎓 自动化实验分析报告生成器 (Pro Max)")
st.markdown("支持：**因变量与中介变量的ANOVA/简单效应一键检验**、**多中介对比**、**完整Model 7/14流程**。")

# --- 2.1 数据上传 ---
with st.container():
    uploaded_file = st.file_uploader("📂 第一步：上传数据 (Excel/CSV)", type=['xlsx', 'csv'])

    if st.button("生成演示数据 (Model 7)"):
        np.random.seed(42)
        N = 250
        df = pd.DataFrame({
            '领导人际资本 (X)': np.random.choice(['高水平', '低水平'], N),
            '权力距离 (W)': np.random.choice(['高权力距离', '低权力距离'], N),
        })
        x_map = {'高水平': 1, '低水平': 0}
        w_map = {'高权力距离': 1, '低权力距离': 0}
        df['X_Code'] = df['领导人际资本 (X)'].map(x_map)
        df['W_Code'] = df['权力距离 (W)'].map(w_map)

        # 操控检验
        df['X_Check'] = 3.0 + 1.5 * df['X_Code'] + np.random.normal(0, 0.7, N)
        df['W_Check'] = 3.0 + 1.2 * df['W_Code'] + np.random.normal(0, 0.7, N)

        # M: 前半段调节 X*W -> M (交互效应显著)
        df['情绪能量 (M)'] = 2 + 0.5 * df['X_Code'] + 0.1 * df['W_Code'] + 1.2 * (
                    df['X_Code'] * df['W_Code']) + np.random.normal(0, 0.5, N)

        # Y: 受到M影响
        df['OCB-I (Y)'] = 2 + 0.5 * df['情绪能量 (M)'] + np.random.normal(0, 0.6, N)

        df = df.drop(columns=['X_Code', 'W_Code'])
        st.session_state['data'] = df
        st.success("已生成演示数据 (Model 7: X与W交互影响M)。")

if uploaded_file:
    try:
        if uploaded_file.name.endswith('.csv'):
            st.session_state['data'] = pd.read_csv(uploaded_file)
        else:
            st.session_state['data'] = pd.read_excel(uploaded_file)
    except:
        pass

if 'data' in st.session_state:
    df = st.session_state['data']
    cols = df.columns.tolist()

    st.markdown("---")
    st.header("⚙️ 第二步：模型配置")

    with st.form("config_form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown("##### 1. 变量映射")
            var_x = st.selectbox("自变量 (IV/X)", cols, index=0)
            var_w = st.selectbox("调节变量 (Mod/W)", [None] + cols, index=1)
            var_y = st.selectbox("因变量 (DV/Y)", cols, index=len(cols) - 1)

        with c2:
            st.markdown("##### 2. 机制变量")
            vars_m = st.multiselect("中介变量 (Med/M, 可多选)", [c for c in cols if c not in [var_x, var_w, var_y]])
            covariates = st.multiselect("控制变量", [c for c in cols if c not in [var_x, var_w, var_y] + vars_m])

            st.markdown("##### 3. 被调节中介配置")
            target_m_for_mod = st.selectbox("选择要分析的主要中介 (用于Model 7/14)", vars_m if vars_m else [None])
            mod_stage = st.radio("调节路径选择", ["前半段 (Model 7: X×W → M)", "后半段 (Model 14: M×W → Y)"])

        with c3:
            st.markdown("##### 4. 操控检验 (可选)")
            check_x = st.selectbox("X 检验题项", [None] + cols)
            check_w = st.selectbox("W 检验题项", [None] + cols)
            n_boot = st.number_input("Bootstrap次数", 1000, 10000, 5000)

        submitted = st.form_submit_button("🚀 开始分析 (Run Analysis)", type="primary")

    # --- 3. 分析执行逻辑 ---
    if submitted:
        df_use = df.copy()
        try:
            df_use, map_x = auto_encode(df_use, var_x)
            col_x = f"{var_x}_Code"

            col_w = None;
            map_w = None
            if var_w:
                df_use, map_w = auto_encode(df_use, var_w)
                col_w = f"{var_w}_Code"

            for m in vars_m: df_use[m] = pd.to_numeric(df_use[m], errors='coerce')
            df_use[var_y] = pd.to_numeric(df_use[var_y], errors='coerce')

        except Exception as e:
            st.error(f"数据预处理失败: {e}")
            st.stop()

        st.markdown("---")

        # === 模块 1: 操控检验 ===
        if check_x or check_w:
            st.subheader("1. 操控检验 (Manipulation Checks)")


            def run_check(grp, score, mapping):
                grp_col = f"{grp}_Code"
                g0 = df_use[df_use[grp_col] == 0][score].dropna()
                g1 = df_use[df_use[grp_col] == 1][score].dropna()
                t, p = stats.ttest_ind(g1, g0)
                n1, n2 = len(g1), len(g0)
                pooled_sd = np.sqrt(((n1 - 1) * g1.var() + (n2 - 1) * g0.var()) / (n1 + n2 - 2))
                d = (g1.mean() - g0.mean()) / pooled_sd
                l0, l1 = get_label(mapping, 0), get_label(mapping, 1)
                sig_txt = "显著高于" if p < 0.05 and t > 0 else "显著低于" if p < 0.05 else "无显著差异于"
                return f"{grp}为{l1}的被试报告的{score} (M={g1.mean():.2f}, SD={g1.std():.2f}) {sig_txt} {l0}组 (M={g0.mean():.2f}, SD={g0.std():.2f}), t({n1 + n2 - 2})={t:.2f}, p{'<0.001' if p < 0.001 else f'={p:.3f}'}, d={d:.2f}。"


            txts = []
            if check_x: txts.append(run_check(var_x, check_x, map_x))
            if check_w and var_w: txts.append(run_check(var_w, check_w, map_w))
            st.info("结果显示：" + " 此外，".join(txts))

        # === 模块 2: ANOVA 与 简单效应 (升级：支持 Y 和 M) ===
        if var_w:
            st.subheader("2. 方差分析与简单效应 (Hypothesis Testing)")
            st.markdown("此处将对 **因变量 (Y)** 以及所有选定的 **中介变量 (M)** 进行交互效应检验。")

            # 定义分析列表：Y 加上所有 M
            analysis_targets = [var_y] + vars_m
            # 创建标签页
            tabs_anova = st.tabs([f"分析目标: {t}" for t in analysis_targets])

            for target_var, tab in zip(analysis_targets, tabs_anova):
                with tab:
                    st.markdown(f"#### 🎯 分析变量：{target_var}")

                    # 1. 主效应与交互作用 (Two-way ANOVA)
                    f_str = f'Q("{target_var}") ~ C(Q("{col_x}")) * C(Q("{col_w}"))'
                    if covariates: f_str += " + " + " + ".join([f'Q("{c}")' for c in covariates])
                    model_a = ols(f_str, data=df_use).fit()
                    anova = sm.stats.anova_lm(model_a, typ=2)

                    # 提取交互项统计量
                    # 交互项通常是第三行（Index 2），但也可能因控制变量位置变化
                    # 寻找包含 ':' 的索引
                    inter_idx = [i for i in anova.index if ':' in i]
                    if inter_idx:
                        row = anova.loc[inter_idx[0]]
                        f_int = row['F']
                        p_int = row['PR(>F)']
                        eta_int = row['sum_sq'] / (row['sum_sq'] + anova.loc['Residual', 'sum_sq'])
                        st.write(
                            f"**交互效应检验 ({var_x} × {var_w}):** F = {f_int:.2f}, p = {p_int:.3f}, η²p = {eta_int:.3f}")
                    else:
                        st.write(anova)

                    # 2. 简单效应分析
                    w_codes = sorted(df_use[col_w].dropna().unique())
                    se_results = []

                    for w_val in w_codes:
                        sub_df = df_use[df_use[col_w] == w_val]
                        sub_model = ols(f'Q("{target_var}") ~ C(Q("{col_x}"))', data=sub_df).fit()
                        sub_anova = sm.stats.anova_lm(sub_model, typ=2)

                        f_val = sub_anova.iloc[0]['F']
                        p_val = sub_anova.iloc[0]['PR(>F)']
                        ss_eff = sub_anova.iloc[0]['sum_sq']
                        ss_res = sub_anova.iloc[1]['sum_sq']
                        eta = ss_eff / (ss_eff + ss_res)
                        df_res = int(sub_anova.iloc[1]['df'])

                        m_x0 = sub_df[sub_df[col_x] == 0][target_var].mean()
                        s_x0 = sub_df[sub_df[col_x] == 0][target_var].std()
                        m_x1 = sub_df[sub_df[col_x] == 1][target_var].mean()
                        s_x1 = sub_df[sub_df[col_x] == 1][target_var].std()

                        se_results.append({
                            'w_val': w_val,
                            'w_label': get_label(map_w, w_val),
                            'm_x0': m_x0, 's_x0': s_x0,
                            'm_x1': m_x1, 's_x1': s_x1,
                            'F': f_val, 'p': p_val, 'eta': eta, 'df': df_res,
                            'x0_label': get_label(map_x, 0),
                            'x1_label': get_label(map_x, 1)
                        })

                    # 3. 自动文字生成
                    high_res = next((r for r in se_results if r['w_val'] == 1), None)
                    low_res = next((r for r in se_results if r['w_val'] == 0), None)

                    text_parts = []


                    def format_se_text(res):
                        p_str = "<0.001" if res['p'] < 0.001 else f"={res['p']:.3f}"
                        comp_str = ""
                        if res['p'] < 0.05:
                            if res['m_x1'] > res['m_x0']:
                                comp_str = f"表现出显著更强的{target_var}"
                            else:
                                comp_str = f"表现出显著更弱的{target_var}"
                        else:
                            comp_str = f"与{res['x1_label']}员工之间的{target_var}差异不显著"

                        stats_str = f"({res['x0_label']}均值={res['m_x0']:.3f}, SD={res['s_x0']:.3f}；{res['x1_label']}均值={res['m_x1']:.3f}, SD={res['s_x1']:.3f}；F(1, {res['df']})={res['F']:.3f}, p{p_str}, η²p={res['eta']:.3f})"
                        return f"当{var_w}为{res['w_label']}时，{res['x1_label']}{var_x}的员工{comp_str} {stats_str}。"


                    if high_res: text_parts.append(format_se_text(high_res))
                    if low_res: text_parts.append(format_se_text(low_res))

                    final_se_text = "如图所示，" + "相反地，".join(text_parts)
                    st.info(f"📝 **简单效应描述：**\n\n{final_se_text}")

                    # 4. 绘图
                    col_fig, col_dummy = st.columns([2, 1])
                    with col_fig:
                        fig, ax = plt.subplots(figsize=(6, 4))
                        bar_w = 0.3;
                        x_p = np.arange(2)

                        m0 = [low_res['m_x0'], high_res['m_x0']]
                        # 使用标准误绘图
                        sem0 = [low_res['s_x0'] / np.sqrt(50), high_res['s_x0'] / np.sqrt(50)]
                        m1 = [low_res['m_x1'], high_res['m_x1']]
                        sem1 = [low_res['s_x1'] / np.sqrt(50), high_res['s_x1'] / np.sqrt(50)]

                        ax.bar(x_p - bar_w / 2, m0, bar_w, color='white', edgecolor='black', yerr=sem0, capsize=5,
                               label=f"{low_res['x0_label']} {var_x}")
                        ax.bar(x_p + bar_w / 2, m1, bar_w, color='black', edgecolor='black', yerr=sem1, capsize=5,
                               label=f"{low_res['x1_label']} {var_x}")

                        # 标签
                        for i, v in enumerate(m0): ax.text(i - bar_w / 2, v + sem0[i] + 0.05, f"{v:.2f}", ha='center')
                        for i, v in enumerate(m1): ax.text(i + bar_w / 2, v + sem1[i] + 0.05, f"{v:.2f}", ha='center',
                                                           color='black')

                        ax.set_xticks(x_p)
                        ax.set_xticklabels([f"{low_res['w_label']} {var_w}", f"{high_res['w_label']} {var_w}"])
                        ax.set_ylabel(target_var)
                        ax.set_ylim(0, max(max(m0), max(m1)) * 1.4)
                        ax.legend(frameon=False)
                        st.pyplot(fig)

        # === 模块 3: 中介效应 ===
        if vars_m:
            st.subheader("3. 中介效应 (Process Model 4)")
            with st.spinner("Bootstrapping Model 4..."):
                cols_req = list(set([col_x, var_y] + vars_m + covariates))
                df_boot = df_use[cols_req].dropna()

                res_m4 = {m: [] for m in vars_m}
                for _ in range(n_boot):
                    s = resample(df_boot)
                    try:
                        a_vals = {}
                        for m in vars_m:
                            f_a = f'Q("{m}") ~ Q("{col_x}")'
                            if covariates: f_a += "+" + "+".join([f'Q("{c}")' for c in covariates])
                            a_vals[m] = ols(f_a, data=s).fit().params[f'Q("{col_x}")']

                        f_b = f'Q("{var_y}") ~ Q("{col_x}") + ' + "+".join([f'Q("{m}")' for m in vars_m])
                        if covariates: f_b += "+" + "+".join([f'Q("{c}")' for c in covariates])
                        mb = ols(f_b, data=s).fit()

                        for m in vars_m:
                            res_m4[m].append(a_vals[m] * mb.params[f'Q("{m}")'])
                    except:
                        continue

                lines = []
                for m in vars_m:
                    mean, se, ll, ul = calc_stats(res_m4[m])
                    sig = "显著" if ll > 0 or ul < 0 else "不显著"
                    lines.append(
                        f"{var_x}通过{m}影响{var_y}的间接效应{sig} (β={mean:.2f}, SE={se:.2f}, 95% CI [{ll:.2f}, {ul:.2f}])")
                st.info("；".join(lines) + "。")

                if len(vars_m) >= 2:
                    diff = np.array(res_m4[vars_m[0]]) - np.array(res_m4[vars_m[1]])
                    dm, dse, dll, dul = calc_stats(diff)
                    dsig = "显著" if dll > 0 or dul < 0 else "不显著"
                    st.write(
                        f"**对比检验 ({vars_m[0]} vs {vars_m[1]}):** 差异{dsig} (Est={dm:.2f}, CI [{dll:.2f}, {dul:.2f}])")

        # === 模块 4: 被调节的中介 ===
        if var_w and target_m_for_mod:
            st.subheader(f"4. 被调节的中介 ({'Model 7' if '前半段' in mod_stage else 'Model 14'})")

            cols_req = list(set([col_x, col_w, target_m_for_mod, var_y] + covariates))
            df_boot_7 = df_use[cols_req].dropna()

            boot_res_mod = {'low': [], 'high': [], 'index': []}

            with st.spinner("Bootstrapping Moderated Mediation..."):
                for _ in range(n_boot):
                    s = resample(df_boot_7)
                    try:
                        s_temp = s.copy()
                        if "前半段" in mod_stage:  # Model 7
                            s_temp['XW'] = s_temp[col_x] * s_temp[col_w]
                            f_m = f'Q("{target_m_for_mod}") ~ Q("{col_x}") + Q("{col_w}") + XW'
                            if covariates: f_m += "+" + "+".join([f'Q("{c}")' for c in covariates])
                            mod_m = ols(f_m, data=s_temp).fit()
                            a1 = mod_m.params[f'Q("{col_x}")']
                            a3 = mod_m.params['XW']

                            f_y = f'Q("{var_y}") ~ Q("{col_x}") + Q("{target_m_for_mod}")'
                            if covariates: f_y += "+" + "+".join([f'Q("{c}")' for c in covariates])
                            mod_y = ols(f_y, data=s_temp).fit()
                            b = mod_y.params[f'Q("{target_m_for_mod}")']

                            ind_low = (a1 + a3 * 0) * b
                            ind_high = (a1 + a3 * 1) * b
                            index = a3 * b
                        else:  # Model 14
                            s_temp['MW'] = s_temp[target_m_for_mod] * s_temp[col_w]
                            f_m = f'Q("{target_m_for_mod}") ~ Q("{col_x}")'
                            if covariates: f_m += "+" + "+".join([f'Q("{c}")' for c in covariates])
                            mod_m = ols(f_m, data=s_temp).fit()
                            a = mod_m.params[f'Q("{col_x}")']

                            f_y = f'Q("{var_y}") ~ Q("{col_x}") + Q("{target_m_for_mod}") + Q("{col_w}") + MW'
                            if covariates: f_y += "+" + "+".join([f'Q("{c}")' for c in covariates])
                            mod_y = ols(f_y, data=s_temp).fit()
                            b1 = mod_y.params[f'Q("{target_m_for_mod}")']
                            b2 = mod_y.params['MW']

                            ind_low = a * (b1 + b2 * 0)
                            ind_high = a * (b1 + b2 * 1)
                            index = a * b2

                        boot_res_mod['low'].append(ind_low)
                        boot_res_mod['high'].append(ind_high)
                        boot_res_mod['index'].append(index)
                    except:
                        continue

            lm, lse, lll, lul = calc_stats(boot_res_mod['low'])
            hm, hse, hll, hul = calc_stats(boot_res_mod['high'])
            im, ise, ill, iul = calc_stats(boot_res_mod['index'])

            res_df = pd.DataFrame({
                "Condition": ["Low W", "High W", "Index (Diff)"],
                "Estimate": [lm, hm, im],
                "SE": [lse, hse, ise],
                "LLCI": [lll, hll, ill],
                "ULCI": [lul, hul, iul]
            })

            st.table(res_df.style.format({'Estimate': '{:.4f}', 'SE': '{:.4f}', 'LLCI': '{:.4f}', 'ULCI': '{:.4f}'}))

            sig_h = "显著" if hll > 0 or hul < 0 else "不显著"
            sig_l = "显著" if lll > 0 or lul < 0 else "不显著"
            sig_i = "显著" if ill > 0 or iul < 0 else "不显著"
            st.info(
                f"📝 **结果描述：** 结果显示，在{var_w}高水平下，{var_x}通过{target_m_for_mod}影响{var_y}的间接效应{sig_h} (Estimate = {hm:.2f}, 95% CI [{hll:.2f}, {hul:.2f}])；在低水平下，该间接效应{sig_l} (Estimate = {lm:.2f}, 95% CI [{lll:.2f}, {lul:.2f}])。判定指数显示，两者的差异{sig_i} (Index = {im:.2f}, 95% CI [{ill:.2f}, {iul:.2f}])。")