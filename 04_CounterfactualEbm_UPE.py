import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, accuracy_score, confusion_matrix

# Carregar o dataset
file_path = 'data/evasao_UPE.csv'
df = pd.read_csv(file_path, delimiter=';')

# Converter as colunas para string antes de aplicar o método .str.replace()
df['var01'] = df['var01'].astype(str).str.replace(',', '.').astype(float)
df['var02'] = df['var02'].astype(str).str.replace(',', '.').astype(float)
df['var03'] = df['var03'].astype(str).str.replace(',', '.').astype(float)
df['var10'] = df['var10'].astype(str).str.replace(',', '.').astype(float)
df['var11'] = df['var11'].astype(str).str.replace(',', '.').astype(float)
df['var12'] = df['var12'].astype(str).str.replace(',', '.').astype(float)
df['var13'] = df['var13'].astype(str).str.replace(',', '.').astype(float)
df['var16'] = df['var16'].astype(str).str.replace(',', '.').astype(float)
df['var17'] = df['var17'].astype(str).str.replace(',', '.').astype(float)
df['var18'] = df['var18'].astype(str).str.replace(',', '.').astype(float)
df['var19'] = df['var19'].astype(str).str.replace(',', '.').astype(float)
df['var20'] = df['var20'].astype(str).str.replace(',', '.').astype(float)
df['var21'] = df['var21'].astype(str).str.replace(',', '.').astype(float)
df['var26'] = df['var26'].astype(str).str.replace(',', '.').astype(float)
df['var27'] = df['var27'].astype(str).str.replace(',', '.').astype(float)
df['var29'] = df['var29'].astype(str).str.replace(',', '.').astype(float)


# ===========================================
# Separar as colunas originais para Fairness (ex. "Disciplina" e "Curso")
# ===========================================
# Vamos manter um DataFrame apenas com as colunas que queremos usar
# na análise de justiça. Assim, teremos cada registro com "Disciplina" original.
df_fairness = df[["Disciplina", "Curso"]].copy()


# Preparar os dados para a seleção de características
# Excluir a coluna 'ALUNO' e o alvo 'EVADIDO' para as características (X)
# Definir o alvo 'EVADIDO' como y
X = df.drop(['ID da Disciplina','Data de Início','Data de Final','Aluno', 'ID do Aluno', 'EVASAO', 'PROBABILIDADE'], axis=1)
y = df['EVASAO']

# Convertendo variáveis categóricas em variáveis dummy/indicadoras
X = pd.get_dummies(X, columns=["Curso", "Disciplina"], dtype=np.int64)

# X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42)

# ===========================================
# Dividir em treino e teste (X, y e df_fairness) de forma sincronizada
# ===========================================
X_train, X_test, y_train, y_test, df_fairness_train, df_fairness_test = train_test_split(
    X, y, df_fairness, 
    test_size=0.20, 
    random_state=42
)

from imblearn.over_sampling import RandomOverSampler

ros = RandomOverSampler(random_state=42, sampling_strategy='minority')
X_train_ros, y_train_ros = ros.fit_resample(X_train, y_train)

# Mostrar a quantidade de registros antes e depois do Random Over Sampler
print("Quantidade de registros no conjunto de treinamento antes do ROS:", X_train.shape[0])
print("Quantidade de registros no conjunto de treinamento depois do ROS:", X_train_ros.shape[0])

# Mostrar a quantidade de instâncias das classes 0 e 1 após o ROS
quantidade_apos_ros = y_train_ros.value_counts()
print("Quantidade de instâncias por classe após o ROS:")
print(quantidade_apos_ros)

from interpret.glassbox import LogisticRegression
from interpret.glassbox import ExplainableBoostingClassifier
import xgboost

from sklearn.model_selection import StratifiedKFold

# Configurar a validação cruzada
cv = StratifiedKFold(n_splits=5)

# Inicializar listas para armazenar os resultados
best_accuracy_lr = 0
accuracy_scores_lr = []
f1_scores_lr = []

best_accuracy_ebm = 0
accuracy_scores_ebm = []
f1_scores_ebm = []

best_accuracy_xgboost = 0
accuracy_scores_xgboost = []
f1_scores_xgboost = []

best_model_lr, best_model_ebm, best_model_xgboost = None, None, None

seed = 42

# Executar a validação cruzada
for train_index, val_index in cv.split(X_train_ros, y_train_ros):
    X_train_fold, X_val_fold = X_train_ros.iloc[train_index], X_train_ros.iloc[val_index]
    y_train_fold, y_val_fold = y_train_ros.iloc[train_index], y_train_ros.iloc[val_index]
    
    # LR
    lr = LogisticRegression(max_iter=3000, random_state=seed)
    lr.fit(X_train_fold, y_train_fold)

    # EBM
    ebm = ExplainableBoostingClassifier(n_jobs=-1)
    ebm.fit(X_train_fold, y_train_fold)

    # XGBOOST
    xgb = xgboost.XGBClassifier(n_estimators=300, max_depth=5)
    xgb.fit(X_train_fold, y_train_fold) 

        
    # Prever no conjunto de validação
    y_pred_lr = lr.predict_proba(X_val_fold)
    y_pred_ebm = ebm.predict(X_val_fold)
    y_pred_xgboost = xgb.predict(X_val_fold)

    # Escolher a coluna da classe positiva (supondo que seja a segunda coluna, index 1)
    y_pred_binary = np.where(y_pred_lr[:, 1] > 0.5, 1, 0)  # Corrigido


    # Calcular a acurácia
    current_accuracy_lr = accuracy_score(y_val_fold, y_pred_binary)
    current_accuracy_ebm = accuracy_score(y_val_fold, y_pred_ebm)
    current_accuracy_xgboost = accuracy_score(y_val_fold, y_pred_xgboost)
    
    # Atualizar o melhor modelo, se necessário
    if current_accuracy_lr > best_accuracy_lr:
        best_accuracy_lr = current_accuracy_lr
        best_model_lr = lr
       
    if current_accuracy_ebm > best_accuracy_ebm:
        best_accuracy_ebm = current_accuracy_ebm
        best_model_ebm = ebm
  
    if current_accuracy_xgboost > best_accuracy_xgboost:
        best_accuracy_xgboost = current_accuracy_xgboost
        best_model_xgboost = xgb

    # Calcular e armazenar as métricas
    accuracy_scores_lr.append(accuracy_score(y_val_fold, y_pred_binary))
    f1_scores_lr.append(f1_score(y_val_fold, y_pred_binary, average='binary'))

    accuracy_scores_ebm.append(accuracy_score(y_val_fold, y_pred_ebm))
    f1_scores_ebm.append(f1_score(y_val_fold, y_pred_ebm, average='binary'))

    accuracy_scores_xgboost.append(accuracy_score(y_val_fold, y_pred_xgboost))
    f1_scores_xgboost.append(f1_score(y_val_fold, y_pred_xgboost, average='binary'))

    
# Exibir os resultados
print("Acurácia por fold LR:", accuracy_scores_lr)
print("F1-Score por fold LR:", f1_scores_lr)
print("Média da Acurácia LR: {:.2f}%".format(np.mean(accuracy_scores_lr) * 100))
print("Média do F1-Score LR: {:.2f}".format(np.mean(f1_scores_lr)))

print("Acurácia por fold EBM:", accuracy_scores_ebm)
print("F1-Score por fold EBM:", f1_scores_ebm)
print("Média da Acurácia EBM: {:.2f}%".format(np.mean(accuracy_scores_ebm) * 100))
print("Média do F1-Score EBM: {:.2f}".format(np.mean(f1_scores_ebm)))

print("Acurácia por fold XGBoost:", accuracy_scores_xgboost)
print("F1-Score por fold XGBoost:", f1_scores_xgboost)
print("Média da Acurácia XGBoost: {:.2f}%".format(np.mean(accuracy_scores_xgboost) * 100))
print("Média do F1-Score XGBoost: {:.2f}".format(np.mean(f1_scores_xgboost)))

import joblib

# Salvar o melhor modelo LR
if best_model_lr is not None:
    joblib.dump(best_model_lr, 'lr_upe_ros.pkl')
    print("Melhor modelo LR salvo com acurácia de {:.2f}%".format(best_accuracy_lr * 100))
else:
    print("Nenhum modelo foi treinado.")


# Salvar o melhor modelo EBM
if best_model_ebm is not None:
    joblib.dump(best_model_ebm, 'ebm_upe_ros.pkl')
    print("Melhor modelo EBM salvo com acurácia de {:.2f}%".format(best_accuracy_ebm * 100))
else:
    print("Nenhum modelo foi treinado.")


# Salvar o melhor modelo XGBOOST
if best_model_xgboost is not None:
    joblib.dump(best_model_xgboost, 'xgboost_upe_ros.pkl')
    print("Melhor modelo XGBOOST salvo com acurácia de {:.2f}%".format(best_accuracy_xgboost * 100))
else:
    print("Nenhum modelo foi treinado.")


import joblib

# Carregando o modelo treinado de volta
lr = joblib.load('lr_upe_ros.pkl')
ebm = joblib.load('ebm_upe_ros.pkl')
xgb = joblib.load('xgboost_upe_ros.pkl')


# Prever no conjunto de validação
y_pred_lr = lr.predict_proba(X_test)

# Escolher a coluna da classe positiva (supondo que seja a segunda coluna, index 1)
y_pred_binary_LR = np.where(y_pred_lr[:, 1] > 0.5, 1, 0)  # Corrigido

print(f"F1 Score LR {f1_score(y_test, y_pred_binary_LR, average='macro')}")
print(f"Accuracy LR {accuracy_score(y_test, y_pred_binary_LR)}")
print('=====================================')


y_pred_ebm = ebm.predict(X_test)
print(f"F1 Score EBM {f1_score(y_test, y_pred_ebm, average='macro')}")
print(f"Accuracy EBM {accuracy_score(y_test, y_pred_ebm)}")
print('=====================================')

y_pred_xgboost = xgb.predict(X_test)
print(f"F1 Score XGBOOST {f1_score(y_test, y_pred_xgboost, average='macro')}")
print(f"Accuracy XGBOOST {accuracy_score(y_test, y_pred_xgboost)}")


from interpret import show

show(lr.explain_global())

show(ebm.explain_global())

import pandas as pd
import numpy as np

class CounterfactualEBM:
    def __init__(self, ebm_model, feature_descriptions=None):
        self.ebm_model = ebm_model
        self.feature_descriptions = feature_descriptions or {}
    
    def generate_counterfactuals(self, instance, reference_data, n_cf=3, mode='educational'):
        """
        Gera contrafactuais de acordo com o modo especificado
        Args:
            mode: 'educational' (para evasão escolar) ou 'generic' (para outros casos)
        """
        if mode == 'educational':
            return self._generate_educational_counterfactuals(instance, reference_data, n_cf)
        else:
            return self._generate_generic_counterfactuals(instance, reference_data, n_cf)
    
    def _generate_educational_counterfactuals(self, student_instance, reference_data, n_cf):
        """Gera contrafactuais específicos para educação"""
        strategies = [
            {'name': 'Aumento de Acessos', 'vars': ['var01', 'var02', 'var03'], 
             'method': 'quantile', 'q': 0.75, 'goal': 'Aumentar frequência de acesso'},
            {'name': 'Engajamento Social', 'vars': ['var12', 'var20', 'var21'], 
             'method': 'quantile', 'q': 0.8, 'goal': 'Melhorar interação com colegas'},
            {'name': 'Participação em Atividades', 'vars': ['var10', 'var27'], 
             'method': 'quantile', 'q': 0.9, 'goal': 'Incentivar participação ativa'},
            {'name': 'Interação com Professores', 'vars': ['var19'], 
             'method': 'max', 'goal': 'Aumentar contato com professores'}
        ]
        
        return self._apply_strategies(student_instance, reference_data, strategies[:n_cf])
    
    def _generate_generic_counterfactuals(self, instance, reference_data, n_cf):
        """Gera contrafactuais genéricos"""
        strategies = [
            {'name': 'Median Strategy', 'method': 'median', 'features': 'positive'},
            {'name': '75th Percentile', 'method': 'quantile', 'q': 0.75},
            {'name': 'Category Flip', 'method': 'flip_categorical'}
        ]
        
        return self._apply_strategies(instance, reference_data, strategies[:n_cf])
    
    def _apply_strategies(self, instance, reference_data, strategies):
        """Aplica estratégias para gerar contrafactuais"""
        counterfactuals = []
        local_exp = self.ebm_model.explain_local(instance.to_frame().T, name='local')
        scores = np.array(local_exp.data(0)['scores'][0])
        
        for strategy in strategies:
            cf = instance.copy()
            changes = {}
            
            if strategy['method'] == 'median':
                top_features = np.argsort(scores)[-3:]
                med = reference_data.median()
                for idx in top_features:
                    feat = instance.index[idx]
                    cf[feat] = med[feat]
                    changes[feat] = cf[feat]
            
            elif strategy['method'] == 'quantile':
                q_val = reference_data.quantile(strategy['q'])
                for var in strategy.get('vars', instance.index[np.argsort(scores)[-2:]]):
                    if reference_data[var].dtype in ['int64', 'float64']:
                        cf[var] = q_val[var]
                        changes[var] = cf[var]
            
            elif strategy['method'] == 'flip_categorical':
                top_feat = instance.index[np.argsort(scores)[-1]]
                if reference_data[top_feat].dtype == 'object':
                    current_val = instance[top_feat]
                    new_val = next(v for v in reference_data[top_feat].unique() if v != current_val)
                    cf[top_feat] = new_val
                    changes[top_feat] = new_val
            
            proba = self.ebm_model.predict_proba(cf.values.reshape(1, -1))[0,1]
            counterfactuals.append({
                'strategy': strategy['name'],
                'instance': cf,
                'probability': proba,
                'changes': changes,
                'goal': strategy.get('goal', 'Modificar características importantes')
            })
        
        return counterfactuals
    
    def display_results(self, instance, counterfactuals, original_proba):
        """Exibe resultados de forma amigável"""
        print(f"Instância Original (Probabilidade: {original_proba:.1%})")
        print("-"*60)
        
        # Mostra features relevantes
        for feat, value in instance.items():
            if feat in self.feature_descriptions:
                print(f"{self.feature_descriptions[feat]}: {value}")
        
        print("\nSugestões de Intervenção:")
        for i, cf in enumerate(counterfactuals, 1):
            print(f"\nOpção {i}: {cf['strategy']}")
            print(f"Objetivo: {cf['goal']}")
            print(f"Nova probabilidade: {cf['probability']:.1%}")
            
            for feat, new_val in cf['changes'].items():
                desc = self.feature_descriptions.get(feat, feat)
                print(f" - {desc}: {instance[feat]} → {new_val}")


feature_descriptions = {
    'var01': 'Acessos semanais à plataforma',
    'var02': 'Acessos no turno matutino',
    'var03': 'Acessos no turno vespertino',
    'var10': 'Participação em atividades',
    'var11': 'Mensagens enviadas (semanais)',
    'var12': 'Acessos aos fóruns',
    'var13': 'Total mensagens enviadas',
    'var17': 'Total mensagens recebidas',
    'var19': 'Mensagens de professores',
    'var20': 'Mensagens de colegas',
    'var21': 'Mensagens para colegas',
    'var26': 'Recursos disponibilizados',
    'var27': 'Atividades disponibilizadas',
    'var29': 'Fóruns de discussão'
}


# Crie o objeto CounterfactualEBM
cf_analyzer = CounterfactualEBM(ebm, feature_descriptions)

# Escolha um aluno para análise (por exemplo, instancia 11 onze do X_test)
student_instance = X_test.iloc[11]  # Ou X_test.loc[ID_ESPECÍFICO] se quiser um aluno específico

# Calcule a probabilidade original de evasão
original_proba = ebm.predict_proba(student_instance.values.reshape(1, -1))[0,1]

# Gere os contrafactuais (usando X_train como referência)
counterfactuals = cf_analyzer.generate_counterfactuals(
    student_instance, 
    X_train, 
    n_cf=3, 
    mode='educational'
)

# Mostre os resultados
cf_analyzer.display_results(student_instance, counterfactuals, original_proba)


for i in range(5):
    print(f"\n{'='*60}\nAnálise do Aluno {i+1}\n{'='*60}")
    student = X_test.iloc[i]
    proba = ebm.predict_proba(student.values.reshape(1, -1))[0,1]
    cfs = cf_analyzer.generate_counterfactuals(student, X_train, mode='educational')
    cf_analyzer.display_results(student, cfs, proba)


# 1. Instanciar o analisador (sem descrições específicas para modo genérico)
cf_analyzer = CounterfactualEBM(ebm)

# 2. Selecionar uma instância para teste (primeira do X_test)
test_instance = X_test.iloc[11]

# 3. Calcular probabilidade original
original_proba = ebm.predict_proba(test_instance.values.reshape(1, -1))[0,1]

# 4. Gerar contrafactuais no modo genérico
counterfactuals = cf_analyzer.generate_counterfactuals(
    instance=test_instance,
    reference_data=X_train,
    n_cf=3,
    mode='generic'
)

# 5. Visualizar resultados
cf_analyzer.display_results(test_instance, counterfactuals, original_proba)


for i in range(3):
    print(f"\n{'='*60}\nAnálise para Instância {i+1}\n{'='*60}")
    instance = X_test.iloc[i]
    proba = ebm.predict_proba(instance.values.reshape(1, -1))[0,1]
    cfs = cf_analyzer.generate_counterfactuals(instance, X_train, mode='generic')
    cf_analyzer.display_results(instance, cfs, proba)

from alibi.explainers import CEM
import numpy as np
import pandas as pd
from typing import Union

def generate_cem_ebm(
    ebm_model,
    instance: Union[np.ndarray, pd.Series, pd.DataFrame],
    X_train: Union[np.ndarray, pd.DataFrame],
    feature_names: list = None,
    mode: str = 'PN',
    kappa: float = 0.1,
    beta: float = 1e-2,
    gamma: float = 1e-2,
    max_iter: int = 1000,
    verbose: bool = False
):
    # 1. Pré-processamento (igual ao seu)
    if isinstance(instance, (pd.Series, pd.DataFrame)):
        instance_np = instance.values.astype(np.float32)
        if feature_names is None:
            feature_names = (instance.index if isinstance(instance, pd.Series)
                             else instance.columns).tolist()
    else:
        instance_np = instance.astype(np.float32)

    if isinstance(X_train, pd.DataFrame):
        X_train_np = X_train.values.astype(np.float32)
        if feature_names is None:
            feature_names = X_train.columns.tolist()
    else:
        X_train_np = X_train.astype(np.float32)

    # 2. Função de predição
    def predict_fn(x: np.ndarray) -> np.ndarray:
        return ebm_model.predict_proba(x.reshape(-1, len(feature_names)))

    # 3. Instanciar o CEM com o parâmetro correto
    cem = CEM(
        predict=predict_fn,                        # <<== use `predict`
        mode=mode,
        shape=(len(feature_names),),
        kappa=kappa,
        beta=beta,
        gamma=gamma,
        max_iterations=max_iter,
        feature_range=(X_train_np.min(axis=0), X_train_np.max(axis=0)),
        eps=(1e-3, 1e-3)                           # tuple, não float
    )                                             
    # 4. Fit para definir `no_info_val`
    cem.fit(X_train_np)

    # 5. Descobrir o rótulo da instância
    y_pred = np.argmax(predict_fn(instance_np.reshape(1, -1)), axis=1)

    # 6. Gerar explicação — agora sem `threshold`, com `Y=...` e `verbose` aqui
    cem_exp = cem.explain(instance_np, Y=y_pred, verbose=verbose)

    # 7. Extrair contrafactual
    cf = cem_exp.PN if mode == 'PN' else cem_exp.PP

    # 8. Montar o resultado
    changed_idx = np.where(cf != instance_np)[0]
    changed = [(feature_names[i], instance_np[i], cf[i]) for i in changed_idx]

    return {
        'explanation': cem_exp,
        'instance': instance_np,
        'counterfactual': cf,
        'feature_names': feature_names,
        'changed_features': changed,
        'num_changes': len(changed),
        'mode': mode
    }

def visualize_cem_results(cem_result: dict):
    print("\n=== Explicação CEM ===")
    print(f"Modo: {cem_result['mode']}")
    print(f"Número de features alteradas: {cem_result['num_changes']}")

    if cem_result['changed_features']:
        print("\nFeatures alteradas:")
        for feat, orig, new in cem_result['changed_features']:
            print(f"- {feat}: {orig:.4f} → {new:.4f}")

    orig_pred = cem_result['explanation'].predict(cem_result['instance'].reshape(1, -1))
    cf_pred   = cem_result['explanation'].predict(cem_result['counterfactual'].reshape(1, -1))
    print(f"\nProbabilidade original: {orig_pred[0,1]:.2%}")
    print(f"Probabilidade contrafactual: {cf_pred[0,1]:.2%}")


# Exemplo de uso
cem_result = generate_cem_ebm(
    ebm_model=ebm,
    instance=X_test.iloc[11],
    X_train=X_train,
    feature_names=ebm.feature_names_in_,
    mode='PN',
    verbose=True
)

visualize_cem_results(cem_result)

import pandas as pd
import dice_ml
import numpy as np

def generate_dice_cf_ebm(
    ebm_model,
    X_train,
    y_train,
    instance,
    total_CFs: int = 3,
    desired_class: str = "opposite",
):
    """
    Gera contrafactuais para um ExplainableBoostingClassifier usando DiCE.
    
    Args:
        ebm_model: Modelo EBM treinado
        X_train: DataFrame de treino com todas as features
        y_train: Rótulos de treino
        instance: Instância a ser explicada (Series ou DataFrame)
        total_CFs: Número de contrafactuais a gerar
        desired_class: Classe desejada ("opposite" ou 0/1)
    
    Returns:
        Objeto DiCE com os contrafactuais
    """
    # ---------- prepara dados para o DiCE ----------
    df_dice = X_train.copy()
    df_dice["EVASAO"] = y_train.values

    # Identifica features contínuas e categóricas
    cont_feats = (
        df_dice.select_dtypes(include=["float", "int"])
        .columns.drop("EVASAO", errors='ignore')
        .tolist()
    )
    cat_feats = (
        df_dice.select_dtypes(include=["object", "category"])
        .columns.tolist()
    )

    # Cria objeto Data do DiCE
    data_dice = dice_ml.Data(
        dataframe=df_dice,
        continuous_features=cont_feats,
        categorical_features=cat_feats,
        outcome_name="EVASAO",
    )

    # ---------- wrapper robusto para previsão ----------
    class EBMWrapper:
        def __init__(self, ebm_model):
            self.ebm_model = ebm_model
        
        def predict(self, X):
            # Converte para DataFrame mantendo todas as features
            if isinstance(X, (pd.Series, np.ndarray)):
                X_df = pd.DataFrame([X], columns=self.ebm_model.feature_names_in_)
            else:
                X_df = X.copy()
            
            # Garante todas as colunas que o modelo espera
            for feat in self.ebm_model.feature_names_in_:
                if feat not in X_df.columns:
                    X_df[feat] = 0  # valor padrão
            
            # Ordena as colunas conforme o modelo espera
            X_df = X_df[self.ebm_model.feature_names_in_]
            
            return self.ebm_model.predict(X_df)
        
        def predict_proba(self, X):
            # Mesma lógica de conversão que predict()
            if isinstance(X, (pd.Series, np.ndarray)):
                X_df = pd.DataFrame([X], columns=self.ebm_model.feature_names_in_)
            else:
                X_df = X.copy()
            
            for feat in self.ebm_model.feature_names_in_:
                if feat not in X_df.columns:
                    X_df[feat] = 0
            
            X_df = X_df[self.ebm_model.feature_names_in_]
            return self.ebm_model.predict_proba(X_df)

    # Cria modelo DiCE com nosso wrapper
    model_dice = dice_ml.Model(
        model=EBMWrapper(ebm_model),
        backend="sklearn",
    )

    explainer = dice_ml.Dice(data_dice, model_dice)

    # ---------- prepara a instância corretamente ----------
    if isinstance(instance, pd.Series):
        inst_df = pd.DataFrame([instance.values], columns=instance.index)
    else:
        inst_df = instance.copy()
    
    # Garante todas as colunas necessárias
    for col in ebm_model.feature_names_in_:
        if col not in inst_df.columns:
            inst_df[col] = 0
    
    # Seleciona apenas as colunas que o modelo espera, na ordem correta
    inst_df = inst_df[ebm_model.feature_names_in_]

    # ---------- gera contrafactuais ----------
    cf = explainer.generate_counterfactuals(
        query_instances=inst_df,
        total_CFs=total_CFs,
        desired_class=desired_class,
    )
    
    return cf

# Exemplo de uso
dice_exp = generate_dice_cf_ebm(
    ebm_model=ebm,
    X_train=X_train,
    y_train=y_train,
    instance=X_test.iloc[11],  # pode ser Series, DataFrame ou array
    total_CFs=3,
    desired_class="opposite",
)

# Visualização dos resultados
dice_exp.visualize_as_dataframe(show_only_changes=True)

import shap
explainer = shap.TreeExplainer(xgb)
shap_values = explainer.shap_values(X)

X_display = X.copy()
# shap.summary_plot(shap_values, X_display, plot_type="bar")
shap.summary_plot(shap_values, X_display)

show(lr.explain_local(X_test[:50], y_test[:50]), 0)

ebm_local = ebm.explain_local(X_test[:50], y_test[:50])
show(ebm_local)


from interpret.blackbox import ShapKernel
import shap

# Reduce the background data samples to a smaller, representative set
K = 100  # You can adjust K based on your specific needs
background_sample = shap.sample(X_train, K)

# Initialize ShapKernel with the reduced background set
shap_explainer = ShapKernel(xgb, background_sample)

# Calculate SHAP values for a subset of the test data
shap_values = shap_explainer.explain_local(X_test[:50], y_test[:50])

# Display the SHAP values for the first instance
show(shap_values, 0)


# Counterfactual SHAP para modelos XGBoost
# Requer cf-shap (https://github.com/jpmorganchase/cf-shap) já instalado.

import numpy as np
import pandas as pd

from cfshap.counterfactuals.knn import KNNCounterfactuals
from cfshap.attribution.shap import TreeExplainer


def cf_shap_xgb(
    xgb_model,
    X_train: pd.DataFrame,
    instance: pd.Series,
    k: int = 50,
    class_index: int = 1,
    random_state: int = 2025,
):
    """
    Gera explicação Counterfactual SHAP (CF-SHAP) para uma instância usando modelo XGBoost.

    Parâmetros
    ----------
    xgb_model : XGBClassifier / Booster
        Modelo XGBoost já treinado.
    X_train : pd.DataFrame
        Conjunto de treino (somente features, sem y).
    instance : pd.Series
        Instância que será explicada (ex.: X_test.iloc[i]).
    k : int, opcional (default=50)
        Nº de vizinhos usados como contrafactuais de fundo.
    class_index : int, opcional (default=1)
        Índice da classe que será atribuída (1 = classe positiva).
    random_state : int, opcional
        Semente para reprodutibilidade.

    Retorna
    -------
    shap_values : np.ndarray  (shape = [n_features])
        Valores SHAP contrafactuais para a instância.
    bg_cf : np.ndarray (k × n_features)
        Conjunto de contrafactuais usado como background.
    """

    # 1. Gerar contrafactuais via K-NN (classe oposta)
    knn_cf = KNNCounterfactuals(
        model=xgb_model,
        scaler=None,
        X=X_train.values,
        n_neighbors=k,
        distance="minkowski",
        random_state=random_state,
    )

    inst_df = instance.to_frame().T  # 1 × n_features
    bg_cf = knn_cf.get_multiple_counterfactuals(inst_df.values)[0]  # k × n_features

    # 2. Criar explainer CF-SHAP com background = contrafactuais
    cf_explainer = TreeExplainer(
        model=xgb_model,
        data=bg_cf,
        class_index=class_index,
        feature_perturbation="interventional",
    )

    # 3. Obter SHAP contrafactual para a instância
    shap_values = cf_explainer.get_attributions(inst_df.values)

    return shap_values, bg_cf

