import os
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.pydantic_v1 import BaseModel, Field
from langchain_core.output_parsers import JsonOutputParser

# 1. Esquema de Análisis de Siniestros
class AnalisisSiniestro(BaseModel):
    culpabilidad_aparente: str = Field(
        ..., 
        description="Determinación de quién causó el accidente según el relato.",
        enum=["Asegurado", "Tercero", "Compartida", "Incierta"]
    )
    tipo_daño: list = Field(
        ..., 
        description="Partes del vehículo afectadas.",
        enum=["Chapa/Pintura", "Motor", "Cristales", "Neumáticos", "Interior"]
    )
    ubicacion_impacto: str = Field(
        ..., 
        description="Zona del coche donde se recibió el golpe principal.",
        enum=["Frontal", "Trasera", "Lateral Izquierdo", "Lateral Derecho", "Techo", "Bajos"]
    )
    gravedad_estimada: str = Field(
        ..., 
        enum=["Leve", "Moderada", "Siniestro Total"]
    )
    resumen_hechos: str = Field(..., description="Descripción técnica breve del accidente.")

# 2. Configuración del LLM
llm = ChatOllama(model="mistral", temperature=0)
parser = JsonOutputParser(pydantic_object=AnalisisSiniestro)

# 3. Prompt de Perito de Seguros
tagging_prompt = ChatPromptTemplate.from_template(
    """
    Actúa como un perito judicial experto en accidentes de tráfico. 
    Analiza la declaración del asegurado para extraer datos estructurados.
    
    CRITERIOS DE CULPABILIDAD:
    - Asegurado: Si admite haber golpeado, saltarse un stop o alcance trasero.
    - Tercero: Si el otro vehículo le golpeó estando parado o no respetó la prioridad.
    
    {format_instructions}
    
    Declaración del Siniestro:
    {input}
    
    Respuesta (JSON):
    """
)

# 4. Datos de Declaraciones (Casos variados)
siniestros_data = [
    "Estaba parado en un semáforo en rojo cuando de repente sentí un impacto brutal por detrás. "
    "El coche de atrás no frenó a tiempo y me ha destrozado todo el maletero y los faros traseros. "
    "El cristal de atrás ha saltado por los aires y ahora el coche no arranca, parece que el golpe llegó al escape.",
    
    "Al salir del garaje no vi que venía una moto por la derecha y le di un golpe lateral. "
    "Mi coche solo tiene unos arañazos en la puerta del copiloto y la aleta delantera derecha abollada, "
    "pero la moto se ha llevado la peor parte. Admito que fue despiste mío al no mirar bien.",
    
    "Me encontré el coche aparcado con la luna delantera rota por una piedra y un golpe en el capó. "
    "No hay testigos ni datos del responsable. El motor parece estar bien, es solo estética y el cristal.",
    
    "Circulaba por la autopista y debido a la lluvia el coche hizo aquaplaning. "
    "Choqué frontalmente contra el guardarraíl. El morro está completamente hundido, sale líquido del motor "
    "y los airbags han saltado. Yo estoy bien pero el coche ha quedado destrozado."
]

siniestros_data = [
    # 1. Alcance trasero (Culpabilidad tercero)
    "Estaba detenido ante un paso de cebra para dejar cruzar a un peatón cuando un furgón comercial me embistió por detrás. "
    "El golpe ha sido muy fuerte; el maletero no cierra, los sensores de aparcamiento están rotos y el parachoques trasero se ha caído. "
    "Siento un latigazo en el cuello y el asiento del conductor parece haberse desplazado.",

    # 2. Error en salida de garaje (Culpabilidad asegurado)
    "Al salir de mi garaje privado, calculé mal la distancia con la columna y he rozado todo el lateral izquierdo. "
    "La puerta del conductor y la trasera están abolladas y con la pintura levantada. "
    "El espejo retrovisor izquierdo también se ha partido y cuelga de los cables.",

    # 3. Accidente en cadena (Culpabilidad compartida/incierta)
    "Circulaba por la M-30 con retenciones. El coche de delante frenó en seco, yo logré frenar a tiempo, "
    "pero el vehículo que venía detrás de mí me golpeó, empujándome contra el de delante. "
    "Tengo daños tanto en el frontal (rejilla y capó) como en la parte trasera (ópticas y parachoques).",

    # 4. Daños por granizo (Sin terceros/Fenómeno atmosférico)
    "Durante la tormenta de ayer, el coche quedó estacionado en la calle y sufrió daños por granizo. "
    "Toda la chapa del techo y el capó presentan pequeños bollos. "
    "Además, una de las lunas laterales traseras tiene una grieta importante por el impacto del hielo.",

    # 5. Maniobra de marcha atrás (Culpabilidad asegurado)
    "Dando marcha atrás para aparcar en batería, no vi que había un bolardo de hierro. "
    "He golpeado los bajos del coche y el escape hace un ruido extraño ahora. "
    "El faldón trasero está partido por la mitad y la matrícula se ha doblado.",

    # 6. Robo y vandalismo (Tercero desconocido)
    "Esta mañana me he encontrado el coche con la ventanilla del copiloto totalmente rota. "
    "Han forzado la cerradura y han intentado arrancar el coche, rompiendo parte del salpicadero y el plástico del volante. "
    "Hay cables sueltos en el interior y la radio ha desaparecido.",

    # 7. No respeto de prioridad - Stop (Culpabilidad asegurado)
    "Llegué a un cruce con señal de Stop, paré, pero al reanudar la marcha no vi que venía un vehículo por la vía principal. "
    "Le golpeé en su lateral con mi parte frontal. Mi coche tiene el radiador perdiendo líquido, "
    "los dos faros delanteros rotos y el capó doblado hacia arriba.",

    # 8. Alcance lateral en rotonda (Culpabilidad tercero)
    "Circulaba por el carril exterior de la rotonda cuando un coche que iba por el carril interior intentó salir directamente. "
    "Me golpeó en mi lateral derecho, desde la aleta delantera hasta la puerta trasera. "
    "Las ruedas derechas han rozado el bordillo y la dirección parece estar desalineada.",

    # 9. Incendio en el motor (Fallo mecánico/Daño motor)
    "Empezó a salir un humo negro muy denso del capó mientras conducía. "
    "Me detuve y vi llamas saliendo de la zona del motor. "
    "Aunque los bomberos llegaron rápido, el compartimento del motor está calcinado y el plástico de las ópticas delanteras se ha derretido por el calor.",

    # 10. Atropello de animal cinegético (Incierta/Leve-Moderada)
    "Anoche, en una carretera secundaria, un jabalí cruzó de repente y no pude esquivarlo. "
    "Impacté frontalmente contra el animal. Se ha roto la defensa delantera, el foco izquierdo y el sensor de temperatura exterior. "
    "Afortunadamente los cristales están intactos y el airbag no llegó a saltar."
]

# 5. Pipeline y Ejecución
prompt_final = tagging_prompt.partial(format_instructions=parser.get_format_instructions())
tagging_chain = prompt_final | llm | parser

print(f"--- Procesando Declaraciones de Siniestros ---\n")

for i, declaracion in enumerate(siniestros_data, 1):
    try:
        resultado = tagging_chain.invoke({"input": declaracion})
        print(f"🚗 SINIESTRO #{i}:")
        print(f"   - Culpabilidad: {resultado.get('culpabilidad_aparente')}")
        print(f"   - Daños en:     {', '.join(resultado.get('tipo_daño', []))}")
        print(f"   - Impacto:      {resultado.get('ubicacion_impacto')}")
        print(f"   - Gravedad:     {resultado.get('gravedad_estimada')}")
        print(f"   - Resumen:      {resultado.get('resumen_hechos')}")
        print("-" * 60)
    except Exception as e:
        # Uso de .get() preventivo para evitar KeyErrors en el print
        print(f"⚠️ Error en reporte {i}: {e}")