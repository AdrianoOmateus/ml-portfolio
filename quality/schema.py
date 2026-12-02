"""Contrato de dados da base limpa (pandera).

Se uma nova carga de dados quebrar o contrato, o modelo não deve ser treinado
nem servido: é o equivalente ao teste de contrato de uma API.
"""
import pandera.pandas as pa
from pandera.pandas import Check, Column, DataFrameSchema

SIM_NAO = ["Yes", "No"]

schema = DataFrameSchema(
    {
        "customerID": Column(str, unique=True),
        "gender": Column(str, Check.isin(["Male", "Female"])),
        "SeniorCitizen": Column(str, Check.isin(SIM_NAO)),
        "Partner": Column(str, Check.isin(SIM_NAO)),
        "Dependents": Column(str, Check.isin(SIM_NAO)),
        "tenure": Column(int, Check.in_range(0, 120)),
        "PhoneService": Column(str, Check.isin(SIM_NAO)),
        "MultipleLines": Column(str, Check.isin(SIM_NAO + ["No phone service"])),
        "InternetService": Column(str, Check.isin(["DSL", "Fiber optic", "No"])),
        **{
            c: Column(str, Check.isin(SIM_NAO + ["No internet service"]))
            for c in ["OnlineSecurity", "OnlineBackup", "DeviceProtection",
                      "TechSupport", "StreamingTV", "StreamingMovies"]
        },
        "Contract": Column(str, Check.isin(["Month-to-month", "One year", "Two year"])),
        "PaperlessBilling": Column(str, Check.isin(SIM_NAO)),
        "PaymentMethod": Column(str, Check.isin([
            "Electronic check", "Mailed check",
            "Bank transfer (automatic)", "Credit card (automatic)"])),
        "MonthlyCharges": Column(float, Check.in_range(0, 500)),
        "TotalCharges": Column(float, Check.ge(0), nullable=False),
        "Churn": Column(int, Check.isin([0, 1])),
    },
    checks=[
        # Regra de negócio: cliente sem nenhum mês de casa ainda não foi cobrado.
        Check(lambda d: (d["tenure"] > 0) | (d["TotalCharges"] == 0),
              name="tenure_zero_implica_total_zero"),
        # O total cobrado não pode ser menor que uma mensalidade para quem já tem 1+ mês
        # (tolerância de 10% para reajustes e descontos).
        Check(lambda d: (d["tenure"] == 0) | (d["TotalCharges"] >= 0.9 * d["MonthlyCharges"]),
              name="total_coerente_com_mensalidade"),
    ],
    strict=True,
    coerce=False,
)


def validate(df):
    """Valida e devolve o DataFrame; levanta SchemaErrors com todos os problemas."""
    return schema.validate(df, lazy=True)
