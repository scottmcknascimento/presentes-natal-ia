import os
from urllib.parse import quote_plus
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Recomendador de Presentes de Natal | IA",
    page_icon="🎄",
    layout="wide",
)

st.title("🎄 Recomendador de Presentes de Natal com Machine Learning")
st.markdown(
    "Informe o perfil da pessoa para o **Random Forest** recomendar os "
    "**3 melhores presentes** e gerar links diretos de busca nas lojas."
)

st.divider()

# Catálogo expandido (inclui itens do Kaggle + Tecnologia + Perfumes e Beleza)
CATALOGO = {
    # Esportes / Calçados
    "Sneakers": {
        "nome": "Tênis Esportivo",
        "termo_busca": "tenis esportivo",
        "imagem": "https://images.unsplash.com/photo-1542291026-7eec264c27ff?w=600",
    },
    "Boots": {
        "nome": "Bota / Coturno",
        "termo_busca": "bota",
        "imagem": "https://images.unsplash.com/photo-1608256246200-53e635b5b65f?w=600",
    },
    "Shoes": {
        "nome": "Sapato Casual / Social",
        "termo_busca": "sapato casual",
        "imagem": "https://images.unsplash.com/photo-1549298916-b41d501d3772?w=600",
    },
    # Roupas
    "Blouse": {
        "nome": "Blusa Estilosa",
        "termo_busca": "blusa",
        "imagem": "https://images.unsplash.com/photo-1564257631407-4deb25f9c8e7?w=600",
    },
    "Sweater": {
        "nome": "Suéter de Malha",
        "termo_busca": "sueter malha",
        "imagem": "https://images.unsplash.com/photo-1576566588028-4147f3842f27?w=600",
    },
    "Jacket": {
        "nome": "Jaqueta Moderna",
        "termo_busca": "jaqueta",
        "imagem": "https://images.unsplash.com/photo-1551028719-00167b16eac5?w=600",
    },
    "T-shirt": {
        "nome": "Camiseta Casual",
        "termo_busca": "camiseta",
        "imagem": "https://images.unsplash.com/photo-1521572163474-6864f9cf17ab?w=600",
    },
    # Acessórios
    "Sunglasses": {
        "nome": "Óculos de Sol UV400",
        "termo_busca": "oculos de sol",
        "imagem": "https://images.unsplash.com/photo-1572635196237-14b3f281503f?w=600",
    },
    "Handbag": {
        "nome": "Bolsa Tiracolo / Mão",
        "termo_busca": "bolsa",
        "imagem": "https://images.unsplash.com/photo-1584917865442-de89df76afd3?w=600",
    },
    "Backpack": {
        "nome": "Mochila Urbana / Viagem",
        "termo_busca": "mochila",
        "imagem": "https://images.unsplash.com/photo-1553062407-98eeb64c6a62?w=600",
    },
    # Tecnologia
    "Smartwatch": {
        "nome": "Smartwatch Relógio Inteligente",
        "termo_busca": "smartwatch relogio inteligente",
        "imagem": "https://images.unsplash.com/photo-1523275335684-37898b6baf30?w=600",
    },
    "Fone Bluetooth": {
        "nome": "Fone de Ouvido Bluetooth",
        "termo_busca": "fone de ouvido bluetooth",
        "imagem": "https://images.unsplash.com/photo-1505740420928-5e560c06d30e?w=600",
    },
    "Kindle": {
        "nome": "Leitor Digital Kindle",
        "termo_busca": "kindle leitor digital",
        "imagem": "https://images.unsplash.com/photo-1544716278-ca5e3f4abd8c?w=600",
    },
    "Caixa de Som Bluetooth": {
        "nome": "Caixa de Som Portátil Bluetooth",
        "termo_busca": "caixa de som bluetooth",
        "imagem": "https://images.unsplash.com/photo-1608043152269-423dbba4e7e1?w=600",
    },
    "Power Bank": {
        "nome": "Carregador Portátil Power Bank",
        "termo_busca": "carregador portatil power bank",
        "imagem": "https://images.unsplash.com/photo-1609091839311-d5365f9ff1c5?w=600",
    },
    # Perfumes e Beleza
    "Perfume Importado": {
        "nome": "Perfume Eau de Parfum",
        "termo_busca": "perfume",
        "imagem": "https://images.unsplash.com/photo-1541643600914-78b084683601?w=600",
    },
    "Kit Skincare": {
        "nome": "Kit Skincare Cuidados com a Pele",
        "termo_busca": "kit skincare",
        "imagem": "https://images.unsplash.com/photo-1556228578-0d85b1a4d571?w=600",
    },
    "Body Splash": {
        "nome": "Body Splash Perfumado",
        "termo_busca": "body splash",
        "imagem": "https://images.unsplash.com/photo-1594035910387-fea47794261f?w=600",
    },
    "Kit Barba e Cuidados": {
        "nome": "Kit Cuidados para Barba",
        "termo_busca": "kit barba",
        "imagem": "https://images.unsplash.com/photo-1621607512214-68297480165e?w=600",
    },
}


def gerar_links_busca(termo_base: str, genero: str, filtro_extra: str = ""):
  """Monta URLs de busca exatas na Amazon e Mercado Livre combinando produto + gênero + filtro."""
  partes = [termo_base, genero.lower()]
  if filtro_extra.strip():
    partes.append(filtro_extra.strip())
  consulta = " ".join(partes)
  query_encoded = quote_plus(consulta)

  url_amazon = f"https://www.amazon.com.br/s?k={query_encoded}"
  url_ml = f"https://lista.mercadolivre.com.br/{query_encoded.replace('+', '-')}"
  return consulta, url_amazon, url_ml


@st.cache_resource
def carregar_modelo_e_colunas():
  if not os.path.exists("modelo_natal.pkl") or not os.path.exists(
      "colunas.pkl"
  ):
    return None, None
  return joblib.load("modelo_natal.pkl"), joblib.load("colunas.pkl")


modelo, colunas_treino = carregar_modelo_e_colunas()

if modelo is None or colunas_treino is None:
  st.error("⚠️ Arquivos `modelo_natal.pkl` ou `colunas.pkl` não encontrados.")
  st.stop()

# Formulário principal
with st.container(border=True):
  st.subheader("🎯 Perfil da Pessoa Presenteada")
  col1, col2, col3, col4 = st.columns([1, 1, 1.3, 1.3])

  with col1:
    genero = st.selectbox("Gênero", ["Masculino", "Feminino"])

  with col2:
    idade = st.slider("Idade", min_value=15, max_value=80, value=28)

  with col3:
    categoria = st.selectbox(
        "Gosto Pessoal",
        [
            "Tecnologia",
            "Perfumes e Beleza",
            "Esportes",
            "Roupas",
            "Acessórios",
        ],
    )

  with col4:
    filtro_extra = st.text_input(
        "Refinar busca (opcional)",
        placeholder="Ex: sem fio, corrida, couro...",
    )

  gerar = st.button(
      "🎁 Sugerir Presentes", type="primary", use_container_width=True
  )

if gerar:
  entrada_df = pd.DataFrame(
      [[idade, genero, categoria]],
      columns=["Age", "Gender", "Category"],
  )

  entrada_encoded = pd.get_dummies(
      entrada_df, columns=["Gender", "Category"], drop_first=False
  ).reindex(columns=colunas_treino, fill_value=0)

  probabilidades = modelo.predict_proba(entrada_encoded)[0]
  classes = modelo.classes_

  top_n = min(3, len(classes))
  top_indices = probabilidades.argsort()[-top_n:][::-1]

  st.subheader("✨ Top 3 Recomendações do Modelo")
  cols_resultado = st.columns(top_n)

  for rank, idx in enumerate(top_indices, start=1):
    item_key = classes[idx]
    prob_pct = probabilidades[idx] * 100

    info = CATALOGO.get(
        item_key,
        {
            "nome": item_key,
            "termo_busca": item_key.lower(),
            "imagem": "https://via.placeholder.com/400x300?text=Presente",
        },
    )

    consulta_usada, link_amazon, link_ml = gerar_links_busca(
        info["termo_busca"], genero, filtro_extra
    )

    with cols_resultado[rank - 1]:
      with st.container(border=True):
        st.image(info["imagem"], use_container_width=True)
        st.markdown(f"### {rank}º · {info['nome']}")
        st.caption(f"Busca gerada: *{consulta_usada}*")
        st.progress(min(max(float(probabilidades[idx]), 0.0), 1.0))
        st.write(f"**Probabilidade:** {prob_pct:.1f}%")

        btn1, btn2 = st.columns(2)
        with btn1:
          st.link_button("🛒 Amazon", link_amazon, use_container_width=True)
        with btn2:
          st.link_button("🤝 Mercado Livre", link_ml, use_container_width=True)
