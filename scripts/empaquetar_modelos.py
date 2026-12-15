import argparse
import json
import zipfile
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
DIRECTORIO_MODELOS = RAIZ / "modelos"
NOMBRE_ZIP = "artefactos.zip"

ARCHIVOS_FIJOS = ("config.json", "X_fondo.joblib")


def archivos_necesarios(directorio=DIRECTORIO_MODELOS):
    directorio = Path(directorio)
    config = json.loads((directorio / "config.json").read_text(encoding="utf-8"))
    nombres = list(ARCHIVOS_FIJOS)
    nombres.append(config["archivo_preprocesador"])
    nombres.append(config["archivo_modelo"])

    faltan = [nombre for nombre in nombres if not (directorio / nombre).is_file()]
    if faltan:
        raise FileNotFoundError(
            f"Faltan artefactos en {directorio}: {faltan}. "
            "Ejecuta antes 'python -m src.train'."
        )
    return nombres


def empaquetar(destino=None, directorio=DIRECTORIO_MODELOS):
    directorio = Path(directorio)
    destino = Path(destino) if destino else DIRECTORIO_MODELOS / NOMBRE_ZIP
    nombres = archivos_necesarios(directorio)

    with zipfile.ZipFile(destino, "w", zipfile.ZIP_DEFLATED) as paquete:
        for nombre in nombres:
            paquete.write(directorio / nombre, arcname=nombre)
    return destino


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Empaqueta config.json, preprocesador, modelo y fondo en un ZIP "
            "que se publica como MODELOS_URL para Render."
        )
    )
    parser.add_argument(
        "--salida",
        default=None,
        help=f"Ruta del ZIP generado (por defecto {NOMBRE_ZIP} en la raiz).",
    )
    ruta = empaquetar(parser.parse_args().salida)
    with zipfile.ZipFile(ruta) as paquete:
        contenido = paquete.namelist()
    print(f"ZIP generado: {ruta}")
    print("Contenido:", ", ".join(contenido))
    print(f"Tamano: {ruta.stat().st_size} bytes")


if __name__ == "__main__":
    main()
