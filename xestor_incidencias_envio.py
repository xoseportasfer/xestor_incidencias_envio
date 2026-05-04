import os
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.pydantic_v1 import BaseModel, Field
from langchain_core.output_parsers import JsonOutputParser

# 1. Esquema de Clasificación de Logística
class IncidenciaEnvio(BaseModel):
    punto_fallo: str = Field(
        ..., 
        description="Fase de la cadena de suministro donde ocurrió el error.",
        enum=["Almacén", "Transporte", "Última Milla", "Desconocido"]
    )
    tipo_problema: str = Field(
        ..., 
        description="Breve descripción de la naturaleza del error (ej. Rotura, Retraso, Extravío)."
    )
    accion_solicitada: str = Field(
        ..., 
        description="Lo que el cliente espera como solución.",
        enum=["Reembolso", "Reenvío", "Información", "Ninguna"]
    )
    gravedad: str = Field(
        ..., 
        description="Nivel de urgencia basado en el tono y el tiempo de retraso.",
        enum=["Baja", "Media", "Alta"]
    )
    resumen_ticket: str = Field(..., description="Resumen de la queja en menos de 10 palabras.")

# 2. Configuración del LLM
llm = ChatOllama(model="mistral", temperature=0)
parser = JsonOutputParser(pydantic_object=IncidenciaEnvio)

# 3. Prompt de Especialista en Logística
tagging_prompt = ChatPromptTemplate.from_template(
    """
    Eres un coordinador de operaciones logísticas. Tu trabajo es analizar las reclamaciones de los clientes
    y determinar exactamente dónde falló el proceso y qué solución piden.

    GUÍA DE PUNTOS DE FALLO:
    - Almacén: Productos faltantes, errores de picking, embalaje defectuoso.
    - Transporte: Retrasos en tránsito entre ciudades, paquetes retenidos en aduanas.
    - Última Milla: El repartidor no pasó, dirección incorrecta, paquete dejado en lugar inseguro.

    {format_instructions}
    
    Reclamación del Cliente:
    {input}
    
    Respuesta (JSON):
    """
)

# 4. Matriz de Incidencias (Casos Variados)
incidencias_data = [
    "Mi pedido #4567 llegó ayer pero la caja estaba totalmente aplastada y uno de los frascos de vidrio venía roto. "
    "Es una vergüenza el poco cuidado que tienen. Quiero que me devuelvan el dinero inmediatamente, no quiero esperar a otro envío.",
    
    "El seguimiento dice que el paquete fue entregado hoy a las 10:00 AM, pero yo he estado en casa todo el día y "
    "aquí no ha llamado nadie. He mirado en el portal y no hay nada. Por favor, vuelvan a mandarlo o busquen dónde está.",
    
    "Pedí tres camisetas y solo han llegado dos dentro del paquete. La bolsa venía perfectamente sellada, "
    "así que asumo que se olvidaron de meter una en el centro de distribución. ¿Me pueden enviar la que falta?",
    
    "Llevo esperando mi sofá una semana. El camión salió de la central hace 4 días y no hay más actualizaciones. "
    "Llamo y nadie me sabe decir en qué carretera está el transportista. Exijo una solución ya o cancelo el pago.",
    
    "El repartidor dejó el paquete tirado encima de la valla del jardín y ha estado lloviendo. "
    "El producto está empapado y no funciona. Quiero que me envíen uno nuevo lo antes posible.",

    # 6. Fallo en Almacén - Error de picking (Producto equivocado)
    "He recibido el paquete #8821 pero dentro hay una cafetera en lugar del aspirador que pedí. "
    "La etiqueta exterior tiene mi nombre correcto, pero alguien en el almacén se ha debido de confundir al meter el producto. "
    "Necesito que recojan esta cafetera y me hagan un reenvío del aspirador correcto lo antes posible, ya que era un regalo.",

    # 7. Fallo en Transporte - Aduanas / Internacional
    "Mi envío internacional lleva retenido en la frontera más de 12 días. "
    "He contactado con la aduana y me dicen que falta una documentación que la empresa de transporte no adjuntó correctamente. "
    "Estoy muy molesto por la falta de información. Si no se soluciona en 48 horas, quiero el reembolso total de mi dinero.",

    # 8. Fallo en Última Milla - Entrega fallida repetida
    "Es la tercera vez que recibo un mensaje diciendo que 'el destinatario estaba ausente' cuando es mentira, "
    "porque trabajo desde casa y nadie ha tocado el timbre. El repartidor de mi zona ni siquiera lo intenta. "
    "Ya no quiero el producto, el servicio es nefasto. Solicito el reembolso íntegro de la compra y de los gastos de envío.",

    # 9. Fallo en Almacén - Embalaje insuficiente (Fragilidad)
    "El paquete ha llegado a tiempo, pero el embalaje era solo un sobre de papel fino para un marco de fotos de cristal. "
    "Como era de esperar, el cristal ha llegado hecho añicos. No es culpa del transportista, es que el producto no iba "
    "protegido para un envío postal. Por favor, mándenme otro pero esta vez usen plástico de burbujas.",

    # 10. Fallo Desconocido / Mixto - Paquete vacío o violado
    "He recogido el paquete del buzón inteligente y, para mi sorpresa, la caja pesaba poquísimo. "
    "Al abrirla, estaba vacía; parece que la cinta aislante del fondo ha sido manipulada y alguien ha extraído el móvil. "
    "No sé si ha sido en el centro de carga o el repartidor. Exijo una investigación y que me vuelvan a mandar el teléfono."

]

# 5. Pipeline y Ejecución
prompt_final = tagging_prompt.partial(format_instructions=parser.get_format_instructions())
tagging_chain = prompt_final | llm | parser

print(f"--- Procesando tickets de incidencias logísticas ---\n")

for i, ticket in enumerate(incidencias_data, 1):
    try:
        resultado = tagging_chain.invoke({"input": ticket})
        print(f"📦 TICKET #{i}:")
        print(f"   - Punto de Fallo: {resultado.get('punto_fallo')}")
        print(f"   - Acción:         {resultado.get('accion_solicitada')}")
        print(f"   - Problema:       {resultado.get('tipo_problema')}")
        print(f"   - Gravedad:       {resultado.get('gravedad')}")
        print(f"   - Resumen:        {resultado.get('resumen_ticket')}")
        print("-" * 55)
    except Exception as e:
        print(f"❌ Error en Ticket #{i}: {e}")