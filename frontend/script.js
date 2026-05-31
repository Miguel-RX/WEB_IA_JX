const API = "http://127.0.0.1:5000";

// ====================
// MASCARILLA
// ====================

function iniciarMascarilla() {

    document.getElementById("camaraMascarilla").src =
        API + "/video_mascarilla";
}

function detenerMascarilla() {

    const img = document.getElementById("camaraMascarilla");

    img.removeAttribute("src");

    setTimeout(() => {
        img.src = "assets_V/IA_voy_V.webp";
    }, 50);
}

// ====================
// EMOCIONES
// ====================

function iniciarEmociones() {

    document.getElementById("camaraEmociones").src =
        API + "/video_emociones";
}

function detenerEmociones() {

    const img = document.getElementById("camaraEmociones");

    img.removeAttribute("src");

    setTimeout(() => {
        img.src = "assets_V/YO_xd.jpg";
    }, 50);
}

// ====================
// RECALIBRAR
// ====================

async function recalibrarEmociones() {

    try {

        const response = await fetch(
            API + "/reset_calibracion"
        );

        const data = await response.json();

        alert(data.message);

    } catch(error) {

        console.error(error);

        alert("Error al recalibrar");
    }
}