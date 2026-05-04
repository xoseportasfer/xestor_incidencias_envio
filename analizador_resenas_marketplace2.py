import os
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.pydantic_v1 import BaseModel, Field
from langchain_core.output_parsers import JsonOutputParser

# 1. Esquema de Análisis de Producto Extendido
class AnalisisResenaCompleto(BaseModel):
    caracteristica_clave: str = Field(
        ..., 
        description="Atributo principal mencionado (Durabilidad, Diseño, Precio, etc.)"
    )
    sentimiento_puntuacion: int = Field(
        ..., 
        description="Puntuación del 1 al 5 (1: Muy Negativo, 3: Neutral, 5: Muy Positivo)",
        ge=1, le=5
    )
    sentimiento_etiqueta: str = Field(
        ..., 
        description="Clasificación emocional de la reseña.",
        enum=["Muy Positivo", "Positivo", "Neutral", "Negativo", "Muy Negativo"]
    )
    menciona_competencia: bool = Field( description="¿Compara con otra marca?", default=False)
    rival_mencionado: str = Field(description="Marca rival detectada.", default="No mencionado")
    veredicto_comparativo: str = Field(
        
        enum=["Superior al rival", "Inferior al rival", "Equivalente", "No aplica"],
        default="No aplica"
    )
    analisis_emocional: str = Field(..., description="Breve explicación del tono del usuario.")


resenas_data = [
    # 1. Tecnología - Auriculares
    "He probado los Sony WH-1000XM5 y estos nuevos auriculares no tienen nada que envidiarles en cancelación de ruido. El diseño es mucho más ergonómico y no pesan tanto tras varias horas de uso. Sin embargo, la calidad de los plásticos me parece algo inferior a la de Bose. Por el precio que tienen, esperaba una funda de transporte más rígida. En general, la funcionalidad táctil es sobresaliente y muy intuitiva. Son una gran opción si buscas tecnología punta sin pagar la marca Apple.",

    # 2. Hogar - Robot Aspirador
    "Llevo dos semanas con el robot y la potencia de succión es increíble en alfombras. Tenía antes una Roomba antigua y esta marca blanca de Amazon la supera en mapeo inteligente. El diseño es compacto y cabe perfectamente debajo de mi sofá, algo que el modelo anterior no hacía. El precio es imbatible para las prestaciones de IA que ofrece. Me preocupa un poco la durabilidad de los cepillos laterales, se ven algo frágiles. Aun así, la aplicación móvil funciona de maravilla y no se cuelga nunca.",

    # 3. Deportes - Reloj Inteligente
    "El reloj es bonito pero la batería dura apenas dos días con el GPS activado. Comparado con el Garmin Fenix que usaba mi hermano, este se queda muy corto para senderismo de larga distancia. El diseño es elegante, parece un reloj de vestir y no uno deportivo. La funcionalidad de medición de oxígeno en sangre es rápida pero no sé si es muy precisa. Es ideal para alguien que va al gimnasio y quiere algo estético. Si eres un atleta profesional, mejor busca otra opción con más autonomía.",

    # 4. Cocina - Freidora de Aire
    "Esta freidora de aire es enorme, perfecta para una familia de cuatro personas. El precio es un poco elevado comparado con la Cosori, pero los materiales se sienten mucho más premium. El diseño de la cesta es fácil de limpiar y no se pega nada la comida. La funcionalidad de precalentado rápido ahorra mucho tiempo por las mañanas. He hecho patatas, pollo y hasta bizcochos con resultados excelentes. Es una inversión que merece la pena si cocinas a diario.",

    # 5. Calzado - Zapatillas de Running
    "Zapatillas extremadamente cómodas para rodajes suaves por asfalto. La amortiguación es superior a las Adidas Ultraboost que jubilé el mes pasado. El diseño es muy llamativo, aunque quizá demasiado brillante para mi gusto. En cuanto a durabilidad, tras 100km la suela no presenta apenas desgaste. El precio es competitivo dentro de la gama alta de running. Me gusta mucho el soporte que dan en el arco del pie. Una compra maestra para corredores de peso medio.",

    # 6. Herramientas - Taladro a batería
    "Este taladro tiene una fuerza sorprendente para su tamaño tan reducido. Es mucho más ligero que mi antiguo Bosch de cable y me permite trabajar en altura sin cansarme. El diseño del agarre es antideslizante y muy cómodo para sesiones largas. Incluye dos baterías, lo cual es un detalle fantástico por este precio. La durabilidad del motor parece buena, ya lo he usado en hormigón y ni se ha calentado. Es una herramienta imprescindible para cualquier aficionado al bricolaje.",

    # 7. Belleza - Secador de pelo
    "El secador es muy potente y reduce el tiempo de secado a la mitad. El diseño es muy parecido al de Dyson pero cuesta una cuarta parte. Los materiales son robustos y el cable es lo suficientemente largo para moverte con libertad. La funcionalidad de aire frío real es genial para sellar el peinado al final. No hace tanto ruido como los secadores convencionales de peluquería. Lo recomiendo totalmente para uso doméstico diario. Una alternativa económica y eficaz a las grandes marcas.",

    # 8. Fotografía - Cámara Mirrorless
    "La calidad de imagen es brutal, especialmente en condiciones de poca luz. El sensor rinde mucho mejor que el de mi anterior Canon EOS de gama media. El diseño del cuerpo es resistente al agua y al polvo, lo cual me da mucha tranquilidad en exteriores. El precio es alto, pero la funcionalidad del autoenfoque al ojo justifica cada céntimo. La durabilidad de la montura del objetivo se nota muy sólida y profesional. Es la mejor cámara que he tenido en años para fotografía de viajes.",

    # 9. Mobiliario - Silla de escritorio
    "Silla muy ergonómica, ideal para pasar más de 8 horas trabajando frente al PC. El diseño es sobrio y encaja bien en cualquier oficina o habitación. He probado sillas de Herman Miller y, aunque esta es más barata, el soporte lumbar es casi igual de bueno. La calidad de materiales de la tela es transpirable y fácil de aspirar. El montaje fue sencillo y todas las piezas encajaron a la primera. Por este precio es difícil encontrar algo mejor en el mercado actual.",

    # 10. Gaming - Ratón inalámbrico
    "Ratón muy ligero y con un sensor que no falla nunca en partidas competitivas. Comparado con el Logitech G Pro, este modelo tiene una forma que se adapta mejor a mi agarre de palma. El diseño con luces LED es personalizable y queda genial en mi setup. La durabilidad de los interruptores mecánicos parece prometedora según el fabricante. El precio es algo elevado pero el rendimiento inalámbrico es indistinguible del cable. La batería dura semanas con una sola carga completa.",

    # 11. Automoción - Aspiradora de coche
    "Aspiradora portátil con una potencia aceptable para limpiezas rápidas del interior. El diseño es muy manejable y llega a rincones difíciles debajo de los asientos. El precio es bajo, por lo que no se le puede pedir la potencia de una Dyson de casa. Los materiales plásticos son un poco sencillos pero cumplen su función. La funcionalidad de carga por USB es muy cómoda para llevarla siempre en el maletero. No sirve para limpiezas profundas de alfombrillas muy sucias. Es un accesorio útil para el mantenimiento semanal.",

    # 12. Sonido - Altavoz Bluetooth
    "El sonido es nítido y con unos graves potentes que no distorsionan al máximo volumen. El diseño es rugoso y parece capaz de aguantar caídas y salpicaduras de agua. Es mucho más potente que el JBL Flip que tenía antes y la batería dura el doble. El precio me parece justo por la calidad de construcción que ofrece. La funcionalidad de emparejar dos altavoces en estéreo funciona sin retardos. Ideal para fiestas en la piscina o días de campo. Un producto redondo en su categoría.",

    # 13. Jardinería - Cortacésped automático
    "Instalar el cable perimetral fue un poco pesado pero el resultado es fantástico. El robot mantiene el césped perfecto sin que yo tenga que mover un dedo. El diseño es discreto y apenas hace ruido mientras trabaja de noche. Es más económico que los modelos de Husqvarna y hace básicamente lo mismo. La durabilidad del chasis se ve buena ante las inclemencias del tiempo. La funcionalidad de regreso a la base de carga es muy precisa. Muy satisfecho con la compra tras el primer mes de uso.",

    # 14. Equipaje - Maleta de cabina
    "Maleta rígida con ruedas que giran 360 grados con total suavidad. El diseño interior está muy bien organizado con varios compartimentos con cremallera. He tenido maletas de Samsonite y esta no tiene nada que envidiarle en resistencia. El precio es una ganga para la calidad que destila en cada costura. La durabilidad de la carcasa parece alta, ya ha sobrevivido a tres vuelos sin un rasguño. El cierre de seguridad TSA funciona perfectamente y da mucha confianza. La mejor opción para viajeros frecuentes que no quieren gastar de más.",

    # 15. Lectura - E-reader
    "La pantalla de tinta electrónica tiene una resolución excelente y no cansa nada la vista. El diseño es muy fino y ligero, se puede sujetar con una sola mano sin esfuerzo. El precio es algo superior al Kindle básico pero la luz cálida regulable lo compensa. La funcionalidad de resistencia al agua me permite leer en la bañera sin miedo. Los materiales traseros tienen un tacto gomoso muy agradable al contacto. La batería dura casi un mes leyendo una hora al día. Es el compañero perfecto para los amantes de la lectura.",

    # 16. Mascotas - Comedero automático
    "Aparato muy práctico para cuando te vas de fin de semana y dejas al gato solo. El diseño es moderno y el depósito de comida es bastante grande. Es mucho más fiable que el modelo de marca blanca que compré en el chino el año pasado. El precio está justificado por la cámara integrada que te permite ver a tu mascota. La funcionalidad de programar las raciones por la app es súper sencilla. Los materiales son de plástico resistente y fáciles de desmontar para lavar. Una tranquilidad extra para los dueños de mascotas.",

    # 17. Climatización - Ventilador de torre
    "Ventilador muy silencioso, perfecto para dejarlo puesto durante la noche en el dormitorio. El diseño vertical ocupa muy poco espacio en comparación con los circulares de toda la vida. El precio es moderado, similar a los modelos de Rowenta pero con más funciones. Incluye un mando a distancia que responde muy bien desde lejos. La funcionalidad de oscilación es amplia y llega a toda la habitación. Los materiales se ven duraderos y la base es bastante estable. Muy buena compra para combatir el calor del verano.",

    # 18. Cocina - Cafetera de cápsulas
    "Cafetera compacta que hace un café con una crema espectacular en pocos segundos. El diseño es minimalista y queda muy bien en cualquier rincón de la cocina. El precio es imbatible porque suele venir con packs de cápsulas de regalo. Es mucho más rápida y limpia que la cafetera italiana que usaba antes. La durabilidad del sistema de perforación parece correcta tras cientos de usos. La funcionalidad de apagado automático ayuda a ahorrar energía sin darse cuenta. Ideal para las mañanas con prisas.",

    # 19. Informática - Monitor Gaming
    "Monitor con una tasa de refresco de 144Hz que hace que todo se vea fluido. El diseño de los marcos es ultra fino, perfecto para montar una configuración de pantalla doble. El precio es competitivo si lo comparas con marcas como ASUS o BenQ. La calidad de los colores del panel IPS es vibrante y muy realista. La funcionalidad de altura regulable es un punto a favor para la ergonomía. Los materiales de la peana son metálicos y dan mucha estabilidad al conjunto. Un monitor equilibrado para jugar y trabajar.",

    # 20. Deporte - Esterilla de Yoga
    "Esterilla con un agarre excelente, no resbala nada incluso si sudas mucho durante la sesión. El diseño es sobrio pero funcional, con líneas de alineación para las posturas. Es algo más cara que las esterillas del Decathlon pero el grosor protege mejor las rodillas. La durabilidad del material es alta, no se desmigaja con el uso intenso. El precio me parece justo por la calidad del caucho natural que utiliza. Se limpia fácilmente con un paño húmedo y seca rápido. Muy recomendada para practicantes regulares de yoga."
]

# 2. Configuración del LLM
llm = ChatOllama(model="mistral", temperature=0.1) 
parser = JsonOutputParser(pydantic_object=AnalisisResenaCompleto)

# 3. Prompt de Analista de Mercado y Sentimiento
tagging_prompt = ChatPromptTemplate.from_template(
    """
    Actúa como un experto en Psicología del Consumidor y Analista de Mercado.
    Tu tarea es procesar reseñas de productos para extraer datos técnicos y emocionales.
    
    INSTRUCCIONES DE SENTIMIENTO:
    - 5 (Muy Positivo): Entusiasmo, recomendaciones claras, uso de superlativos.
    - 3 (Neutral): Descripción de hechos sin carga emocional o balance perfecto de pros/contras.
    - 1 (Muy Negativo): Ira, decepción profunda, advertencias a otros compradores.

    {format_instructions}
    
    Reseña del Cliente:
    {input}
    
    Respuesta (JSON):
    """
)

# 4. Pipeline
prompt_final = tagging_prompt.partial(format_instructions=parser.get_format_instructions())
tagging_chain = prompt_final | llm | parser

# Ejemplo de ejecución con una reseña compleja
test_resena = (
    "Increíble calidad de sonido, superan por mucho a mis antiguos JBL. "
    "Sin embargo, el precio me parece un robo a mano armada para lo que son los materiales. "
    "Me siento un poco estafado aunque funcionen bien."
)

try:
    resultado = tagging_chain.invoke({"input": test_resena})
    
    print("--- Resultado del Análisis 360° ---")
    
    # Extraemos con seguridad
    sentimiento = resultado.get('sentimiento_etiqueta', 'N/A')
    puntuacion = resultado.get('sentimiento_puntuacion', 0)
    foco = resultado.get('caracteristica_clave', 'No detectado')
    
    # Manejo seguro de la competencia para evitar el KeyError
    rival = resultado.get('rival_mencionado', 'Ninguno')
    veredicto = resultado.get('veredicto_comparativo', 'No aplica')

    print(f"Sentimiento: {sentimiento} ({puntuacion}/5)")
    print(f"Emoción: {resultado.get('analisis_emocional', 'Sin detalle')}")
    print(f"Foco: {foco}")
    print(f"Competencia: {rival} -> {veredicto}")

except Exception as e:
    print(f"⚠️ Error inesperado: {e}")

print(f"--- Iniciando Análisis de {len(resenas_data)} Reseñas ---\n")

for i, texto in enumerate(resenas_data, 1):
    try:
        # Ejecutar la cadena para cada reseña
        resultado = tagging_chain.invoke({"input": texto})
        
        print(f"✅ ANÁLISIS #{i}")
        print(f"   Sentimiento: {resultado.get('sentimiento_etiqueta')} ({resultado.get('sentimiento_puntuacion')}/5)")
        print(f"   Foco:        {resultado.get('caracteristica_clave')}")
        print(f"   Competencia: {resultado.get('rival_mencionado')} -> {resultado.get('veredicto_comparativo')}")
        print(f"   Resumen:     {resultado.get('analisis_emocional')[:75]}...") # Cortamos para legibilidad
        print("-" * 50)
        
    except Exception as e:
        print(f"❌ Error en reseña {i}: {e}")