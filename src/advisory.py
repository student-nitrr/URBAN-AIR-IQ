from __future__ import annotations

from src.aqi import aqi_category


GROUP_TEXT = {
    "General population": {
        "English": "Reduce prolonged outdoor exertion when symptoms appear.",
        "Hindi": "लक्षण दिखाई देने पर लंबे समय तक बाहर मेहनत करने से बचें।",
    },
    "Children": {
        "English": "Move sports and assemblies indoors and limit roadside exposure.",
        "Hindi": "खेल और सभा को घर के अंदर करें तथा सड़क किनारे संपर्क कम रखें।",
    },
    "Elderly people": {
        "English": "Avoid peak-pollution hours and keep prescribed medicines available.",
        "Hindi": "अधिक प्रदूषण वाले समय में बाहर न जाएँ और निर्धारित दवाएँ पास रखें।",
    },
    "Outdoor workers": {
        "English": "Use task rotation, scheduled breaks and a well-fitted protective mask.",
        "Hindi": "काम की बारी बदलें, नियमित विराम लें और सही फिटिंग वाला मास्क पहनें।",
    },
    "People with asthma": {
        "English": "Follow the asthma action plan and seek medical advice if breathing worsens.",
        "Hindi": "अस्थमा एक्शन प्लान का पालन करें और सांस बिगड़ने पर डॉक्टर से संपर्क करें।",
    },
}


CATEGORY_TEXT = {
    "Good": {
        "English": "Air quality is suitable for normal outdoor activity.",
        "Hindi": "वायु गुणवत्ता सामान्य बाहरी गतिविधियों के लिए उपयुक्त है।",
    },
    "Satisfactory": {
        "English": "Sensitive people may notice mild discomfort after long exposure.",
        "Hindi": "संवेदनशील लोगों को लंबे संपर्क के बाद हल्की परेशानी हो सकती है।",
    },
    "Moderate": {
        "English": "Sensitive groups should reduce prolonged outdoor activity.",
        "Hindi": "संवेदनशील समूह लंबे समय की बाहरी गतिविधि कम करें।",
    },
    "Poor": {
        "English": "Limit outdoor exertion, especially near traffic corridors.",
        "Hindi": "बाहर की मेहनत कम करें, विशेषकर अधिक यातायात वाले क्षेत्रों में।",
    },
    "Very Poor": {
        "English": "Avoid strenuous outdoor activity and keep windows closed during peaks.",
        "Hindi": "कठिन बाहरी गतिविधि से बचें और अधिक प्रदूषण के समय खिड़कियाँ बंद रखें।",
    },
    "Severe": {
        "English": "Stay indoors as much as possible and follow local emergency guidance.",
        "Hindi": "यथासंभव घर के अंदर रहें और स्थानीय आपातकालीन निर्देशों का पालन करें।",
    },
}


def health_advisory(aqi: float, group: str, language: str = "English") -> dict:
    category = aqi_category(aqi)
    base = CATEGORY_TEXT[category][language]
    group_message = GROUP_TEXT[group][language]

    if language == "Hindi":
        headline = f"AQI {round(aqi)} — {category}"
        message = f"{base} {group_message}"
        hotline_note = "गंभीर सांस की समस्या होने पर तुरंत स्थानीय चिकित्सा सहायता लें।"
    else:
        headline = f"AQI {round(aqi)} — {category}"
        message = f"{base} {group_message}"
        hotline_note = "Seek urgent local medical help for severe breathing difficulty."

    return {
        "headline": headline,
        "category": category,
        "message": message,
        "medical_note": hotline_note,
    }
