"use client";

import React, { useMemo, useState, useEffect, useCallback } from "react";
import {
  APIProvider,
  Map,
  Marker,
  Circle,
  InfoWindow,
  useMapsLibrary,
  useMap,
} from "@vis.gl/react-google-maps";

const INDIA_CENTER = { lat: 22.5937, lng: 78.9629 };
const INDIA_BOUNDS = {
  north: 37.6,
  south: 6.2,
  east: 97.7,
  west: 68.0,
};

function toRad(value) {
  return (value * Math.PI) / 180;
}

function distanceMeters(a, b) {
  if (!a || !b) return 0;
  const earthRadius = 6371008.8;
  const lat1 = toRad(a.lat);
  const lat2 = toRad(b.lat);
  const dLat = toRad(b.lat - a.lat);
  const dLng = toRad(b.lng - a.lng);
  const haversine =
    Math.sin(dLat / 2) ** 2 +
    Math.cos(lat1) * Math.cos(lat2) * Math.sin(dLng / 2) ** 2;
  return 2 * earthRadius * Math.atan2(Math.sqrt(haversine), Math.sqrt(1 - haversine));
}

function areaFromRadius(radiusMeters) {
  return radiusMeters > 0 ? Math.PI * radiusMeters ** 2 : 0;
}

function areaFromViewport(viewport) {
  if (!viewport) return 0;

  const northSouth = distanceMeters(
    { lat: viewport.north, lng: viewport.west },
    { lat: viewport.south, lng: viewport.west }
  );
  const eastWest = distanceMeters(
    { lat: viewport.north, lng: viewport.west },
    { lat: viewport.north, lng: viewport.east }
  );
  return northSouth * eastWest;
}

function formatArea(areaSquareMeters) {
  return {
    km: areaSquareMeters > 0 ? (areaSquareMeters / 1_000_000).toFixed(3) : "",
    meters: areaSquareMeters > 0 ? areaSquareMeters.toFixed(2) : "",
  };
}

function getAreaSquareMeters(area) {
  if (!area) return 0;
  if (area.areaSquareMeters != null) return area.areaSquareMeters;
  if (area.viewport) return areaFromViewport(area.viewport);
  return areaFromRadius(area.radiusMeters);
}

function findAreaAtDrop(projection, areas, dropLatLng, dropPixel) {
  let bestId = null;
  let bestScore = Infinity;

  areas.forEach((area) => {
    const dist = distanceMeters(area.center, dropLatLng);
    const contains = dist <= (area.radiusMeters || 0);
    const pinPixel = projection.fromLatLngToContainerPixel(
      new google.maps.LatLng(area.center.lat, area.center.lng)
    );
    const pixelDist = pinPixel
      ? Math.hypot(dropPixel.x - pinPixel.x, dropPixel.y - pinPixel.y)
      : Infinity;
    const onPin = pixelDist <= 28;

    if (!contains && !onPin) return;

    const score = contains ? area.radiusMeters : dist;
    if (score < bestScore) {
      bestScore = score;
      bestId = area.id;
    }
  });

  return bestId;
}

function todayString() {
  const now = new Date();
  const year = now.getFullYear();
  const month = String(now.getMonth() + 1).padStart(2, "0");
  const day = String(now.getDate()).padStart(2, "0");
  return `${year}-${month}-${day}`;
}

function getRiskVisuals(riskLevel) {
  switch (riskLevel) {
    case "HIGH":
      return {
        strokeColor: "#dc2626",
        fillColor: "#ef4444",
        badgeClass: "risk-high",
        text: "HIGH",
      };
    case "MEDIUM":
      return {
        strokeColor: "#d97706",
        fillColor: "#f59e0b",
        badgeClass: "risk-medium",
        text: "MEDIUM",
      };
    case "LOW":
      return {
        strokeColor: "#16a34a",
        fillColor: "#22c55e",
        badgeClass: "risk-low",
        text: "LOW",
      };
    default:
      return {
        strokeColor: "#2563eb",
        fillColor: "#3b82f6",
        badgeClass: "",
        text: "UNASSESSED",
      };
  }
}

async function callPredictionApi(areasToPredict) {
  const payload = {
    areas: areasToPredict.map((a) => ({
      id: a.id,
      name: a.name || "Area",
      latitude: a.center.lat,
      longitude: a.center.lng,
      date: a.date || todayString(),
      custom_rainfall_1d: a.customRainfall ?? null,
    })),
  };

  // 1. Try Next.js rewrites proxy /api/predict
  try {
    const res = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    if (res.ok) {
      return await res.json();
    }
  } catch (err) {
    console.warn("Proxy /api/predict unreachable, trying direct endpoint...", err);
  }

  // 2. Direct fallback to Python backend
  const directRes = await fetch("http://127.0.0.1:5000/predict", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });

  if (!directRes.ok) {
    const errData = await directRes.json().catch(() => ({}));
    throw new Error(errData.error || `Prediction failed with status ${directRes.status}`);
  }
  return await directRes.json();
}

async function pingBackend() {
  try {
    const res = await fetch("/api/health");
    if (res.ok) return true;
  } catch {
    // try direct
    try {
      const direct = await fetch("http://127.0.0.1:5000/health");
      if (direct.ok) return true;
    } catch {
      return false;
    }
  }
  return false;
}

function PlaceSearch({ onPlaceSelect }) {
  const places = useMapsLibrary("places");
  const map = useMap();
  const [query, setQuery] = useState("");
  const [predictions, setPredictions] = useState([]);
  const [isSearching, setIsSearching] = useState(false);
  const [selectedPrediction, setSelectedPrediction] = useState(null);
  const [highlightedPredictionIndex, setHighlightedPredictionIndex] = useState(-1);
  const [isSubmitting, setIsSubmitting] = useState(false);

  useEffect(() => {
    if (!places || query.trim().length < 2) {
      setPredictions([]);
      return undefined;
    }

    if (
      selectedPrediction &&
      (query === selectedPrediction.text?.toString() ||
       query === selectedPrediction.mainText?.toString())
    ) {
      return undefined;
    }

    const timeoutId = window.setTimeout(() => {
      setIsSearching(true);
      places.AutocompleteSuggestion.fetchAutocompleteSuggestions({
        input: query.trim(),
        includedRegionCodes: ["in"],
      })
        .then(({ suggestions }) => {
          setPredictions(
            (suggestions || [])
              .map((suggestion) => suggestion.placePrediction)
              .filter(Boolean)
          );
          setHighlightedPredictionIndex(-1);
        })
        .catch(() => {
          setPredictions([]);
          setHighlightedPredictionIndex(-1);
        })
        .finally(() => setIsSearching(false));
    }, 250);

    return () => window.clearTimeout(timeoutId);
  }, [places, query, selectedPrediction]);

  function choosePrediction(prediction) {
    const displayName = prediction.text?.toString() || prediction.mainText?.toString() || "";
    setQuery(displayName);
    setSelectedPrediction(prediction);
    setPredictions([]);
    setHighlightedPredictionIndex(-1);
  }

  async function handleSearch(prediction = selectedPrediction, displayName = query) {
    if (!prediction || !places || !map) return;

    const placeId = prediction.placeId;
    const resourceName = prediction.resourceName || (placeId ? `places/${placeId}` : null);
    const resolvedPlaceId = placeId || resourceName?.split("/").pop();
    if (!placeId && !resourceName) {
      console.warn("Selected place prediction does not include a Google place identifier.");
      return;
    }

    setIsSubmitting(true);
    try {
      const place = new places.Place(
        placeId ? { id: placeId } : { resourceName }
      );
      await place.fetchFields({ fields: ["location", "viewport"] });

      const location = place.location;
      if (location) {
        const coords = { lat: location.lat(), lng: location.lng() };
        const viewport = place.viewport?.toJSON?.() || null;

        if (place.viewport) {
          map.fitBounds(place.viewport);
        } else {
          map.panTo(coords);
          map.setZoom(10);
        }

        onPlaceSelect({
          name: displayName,
          center: coords,
          viewport,
          placeId: resolvedPlaceId,
          areaSquareMeters: areaFromViewport(viewport),
        });
      }
    } catch (err) {
      console.error("Failed to fetch place details:", err);
    } finally {
      setIsSubmitting(false);
    }
  }

  return (
    <div className="place-search">
      <div className="place-search-input-wrap">
        <span aria-hidden="true">⌕</span>
        <input
          type="search"
          value={query}
          placeholder="Search a state, district, city..."
          aria-label="Search for a geographic area"
          onChange={(event) => {
            setQuery(event.target.value);
            if (selectedPrediction) setSelectedPrediction(null);
            setHighlightedPredictionIndex(-1);
          }}
          onKeyDown={(event) => {
            if (event.key === "ArrowDown" && predictions.length > 0) {
              event.preventDefault();
              setHighlightedPredictionIndex((currentIndex) =>
                currentIndex < predictions.length - 1 ? currentIndex + 1 : 0
              );
            } else if (event.key === "ArrowUp" && predictions.length > 0) {
              event.preventDefault();
              setHighlightedPredictionIndex((currentIndex) =>
                currentIndex > 0 ? currentIndex - 1 : predictions.length - 1
              );
            } else if (event.key === "Enter") {
              const highlightedPrediction = predictions[highlightedPredictionIndex];
              if (highlightedPrediction) {
                event.preventDefault();
                const displayName =
                  highlightedPrediction.text?.toString() ||
                  highlightedPrediction.mainText?.toString() ||
                  "";
                choosePrediction(highlightedPrediction);
                handleSearch(highlightedPrediction, displayName);
              } else if (selectedPrediction) {
                event.preventDefault();
                handleSearch();
              }
            }
          }}
        />
        {isSearching && <span className="search-spinner" aria-label="Searching" />}
      </div>
      {predictions.length > 0 && (
        <ul className="place-results">
          {predictions.map((prediction, index) => (
            <li key={prediction.placeId}>
              <button
                type="button"
                className={index === highlightedPredictionIndex ? "highlighted" : ""}
                onClick={() => {
                  const displayName =
                    prediction.text?.toString() || prediction.mainText?.toString() || "";
                  choosePrediction(prediction);
                  handleSearch(prediction, displayName);
                }}
              >
                <strong>{prediction.mainText?.toString() || prediction.text?.toString()}</strong>
                <span>{prediction.secondaryText?.toString() || ""}</span>
              </button>
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}

function MapEvents({
  mode,
  center,
  setCenter,
  setLiveRadius,
  setMode,
  selectedDate,
  setAreas,
  selectedAreaId,
  setSelectedAreaId,
  areas,
}) {
  const map = useMap();

  useEffect(() => {
    if (!map) return;

    const clickListener = google.maps.event.addListener(map, "click", (event) => {
      const latLng = event.latLng;
      if (!latLng) return;

      const coords = { lat: latLng.lat(), lng: latLng.lng() };

      if (mode === "PLACING") {
        setCenter(coords);
        setLiveRadius(0);
        setMode("DRAWING");
      } else if (mode === "DRAWING") {
        if (center) {
          const radiusMeters = distanceMeters(center, coords);
          setAreas((prev) => [
            ...prev,
            {
              id: crypto.randomUUID(),
              name: `Area ${prev.length + 1}`,
              date: selectedDate || todayString(),
              center: { ...center },
              radiusMeters,
              areaSquareMeters: areaFromRadius(radiusMeters),
            },
          ]);
          setCenter(null);
          setLiveRadius(0);
          setMode("IDLE");
        }
      } else if (mode === "EDITING") {
        const areaToEdit = areas.find((a) => a.id === selectedAreaId);
        if (areaToEdit) {
          const radiusMeters = distanceMeters(areaToEdit.center, coords);
          setAreas((prev) =>
            prev.map((a) =>
              a.id === selectedAreaId
                ? { ...a, radiusMeters, areaSquareMeters: areaFromRadius(radiusMeters) }
                : a
            )
          );
          setLiveRadius(0);
          setMode("IDLE");
          setSelectedAreaId(null);
        }
      }
    });

    const moveListener = google.maps.event.addListener(map, "mousemove", (event) => {
      const latLng = event.latLng;
      if (!latLng) return;
      const cursor = { lat: latLng.lat(), lng: latLng.lng() };

      if (mode === "DRAWING" && center) {
        setLiveRadius(distanceMeters(center, cursor));
      } else if (mode === "EDITING") {
        const areaToEdit = areas.find((a) => a.id === selectedAreaId);
        if (areaToEdit) {
          setLiveRadius(distanceMeters(areaToEdit.center, cursor));
        }
      }
    });

    return () => {
      google.maps.event.removeListener(clickListener);
      google.maps.event.removeListener(moveListener);
    };
  }, [map, mode, center, selectedDate, setCenter, setLiveRadius, setMode, setAreas, selectedAreaId, setSelectedAreaId, areas]);

  return null;
}

function DragDropManager({ isDraggingDelete, setIsDraggingDelete, areas, deleteArea }) {
  const map = useMap();
  const overlayRef = React.useRef(null);

  useEffect(() => {
    if (!map) return;

    const overlay = new google.maps.OverlayView();
    overlay.draw = () => {};
    overlay.setMap(map);
    overlayRef.current = overlay;

    return () => {
      overlay.setMap(null);
      overlayRef.current = null;
    };
  }, [map]);

  useEffect(() => {
    if (!isDraggingDelete) return;

    const handleMouseUp = (e) => {
      try {
        const projection = overlayRef.current?.getProjection();
        const mapDiv = map?.getDiv();
        if (projection && mapDiv) {
          const rect = mapDiv.getBoundingClientRect();
          const x = e.clientX - rect.left;
          const y = e.clientY - rect.top;
          const insideMap = x >= 0 && y >= 0 && x <= rect.width && y <= rect.height;

          if (insideMap) {
            const latLng = projection.fromContainerPixelToLatLng(
              new google.maps.Point(x, y)
            );
            if (latLng) {
              const dropLatLng = { lat: latLng.lat(), lng: latLng.lng() };
              const areaToDelete = findAreaAtDrop(projection, areas, dropLatLng, { x, y });
              if (areaToDelete) {
                deleteArea(areaToDelete);
              }
            }
          }
        }
      } finally {
        setIsDraggingDelete(false);
      }
    };

    window.addEventListener("mouseup", handleMouseUp);
    return () => window.removeEventListener("mouseup", handleMouseUp);
  }, [isDraggingDelete, map, areas, deleteArea, setIsDraggingDelete]);

  return null;
}

function SelectedBoundary({ placeIds, mapId }) {
  const map = useMap();

  useEffect(() => {
    if (!map || !mapId || placeIds.length === 0 || !google.maps.FeatureType) return undefined;
    const selectedPlaceIds = new Set(placeIds);

    const featureTypes = [
      google.maps.FeatureType.ADMINISTRATIVE_AREA_LEVEL_1,
      google.maps.FeatureType.ADMINISTRATIVE_AREA_LEVEL_2,
      google.maps.FeatureType.LOCALITY,
    ].filter(Boolean);
    let layers;

    try {
      layers = featureTypes
        .map((featureType) => map.getFeatureLayer(featureType))
        .filter(Boolean);
    } catch {
      return undefined;
    }

    const style = ({ feature }) => {
      if (!selectedPlaceIds.has(feature.placeId)) return null;

      return {
        fillColor: "#2563eb",
        fillOpacity: 0.18,
        strokeColor: "#1d4ed8",
        strokeOpacity: 1,
        strokeWeight: 3,
      };
    };

    try {
      layers.forEach((layer) => {
        layer.style = style;
      });
    } catch {
      return undefined;
    }

    return () => {
      layers.forEach((layer) => {
        layer.style = null;
      });
    };
  }, [map, mapId, placeIds]);

  return null;
}

export default function DisasterMap() {
  const apiKey = process.env.NEXT_PUBLIC_GOOGLE_MAPS_API_KEY;
  const mapId = process.env.NEXT_PUBLIC_GOOGLE_MAPS_MAP_ID;
  const boundariesEnabled = process.env.NEXT_PUBLIC_GOOGLE_MAPS_BOUNDARIES_ENABLED === "true";

  // State Machine: 'IDLE' | 'PLACING' | 'DRAWING' | 'EDITING'
  const [mode, setMode] = useState("IDLE");
  const [center, setCenter] = useState(null);
  const [liveRadius, setLiveRadius] = useState(0);
  const [selectedAreaId, setSelectedAreaId] = useState(null);
  const [selectedDate, setSelectedDate] = useState("");
  const [areas, setAreas] = useState([]);
  const [isTableCollapsed, setIsTableCollapsed] = useState(false);
  const [isDraggingDelete, setIsDraggingDelete] = useState(false);
  const [dragPos, setDragPos] = useState({ x: 0, y: 0 });
  const [showRadiusNotice, setShowRadiusNotice] = useState(false);
  const [infoWindowArea, setInfoWindowArea] = useState(null);

  // Prediction & Backend state
  const [backendOnline, setBackendOnline] = useState(null); // null = checking, true, false
  const [isPredicting, setIsPredicting] = useState(false);
  const [predictionStatus, setPredictionStatus] = useState(null);

  const boundaryPlaceIds = useMemo(
    () => areas.map((area) => area.placeId).filter(Boolean),
    [areas]
  );

  useEffect(() => {
    setSelectedDate(todayString());
    // Initial health check
    pingBackend().then(setBackendOnline);
    const interval = setInterval(() => {
      pingBackend().then(setBackendOnline);
    }, 15000);
    return () => clearInterval(interval);
  }, []);

  useEffect(() => {
    if (mode === "PLACING" || mode === "DRAWING") {
      setSelectedAreaId(null);
    }
  }, [mode]);

  useEffect(() => {
    const handleMouseMove = (e) => {
      if (isDraggingDelete) {
        setDragPos({ x: e.clientX, y: e.clientY });
      }
    };
    window.addEventListener("mousemove", handleMouseMove);
    return () => window.removeEventListener("mousemove", handleMouseMove);
  }, [isDraggingDelete]);

  const updateArea = useCallback((id, updates) => {
    setAreas((prev) =>
      prev.map((area) => (area.id === id ? { ...area, ...updates } : area))
    );
  }, []);

  const deleteArea = useCallback((id) => {
    setAreas((prev) => prev.filter((area) => area.id !== id));
    if (selectedAreaId === id) {
      setSelectedAreaId(null);
    }
    if (infoWindowArea?.id === id) {
      setInfoWindowArea(null);
    }
  }, [selectedAreaId, infoWindowArea]);

  // Model Prediction Runner
  const runPredictions = useCallback(
    async (targetAreas) => {
      if (!targetAreas || targetAreas.length === 0) {
        alert("Please create or search for at least one area first.");
        return;
      }

      setIsPredicting(true);
      setPredictionStatus({
        message: `Extracting hydrological, terrain & rainfall features for ${targetAreas.length} location(s)...`,
        type: "loading",
      });

      try {
        const response = await callPredictionApi(targetAreas);
        const results = response.results || [];
        const resultMap = Object.fromEntries(results.map((r) => [r.id, r]));

        setAreas((prev) =>
          prev.map((area) => {
            const pred = resultMap[area.id];
            if (pred) {
              return {
                ...area,
                prediction: pred,
              };
            }
            return area;
          })
        );

        // Calculate summary
        const highCount = results.filter((r) => r.risk_level === "HIGH").length;
        const medCount = results.filter((r) => r.risk_level === "MEDIUM").length;
        const lowCount = results.filter((r) => r.risk_level === "LOW").length;

        setPredictionStatus({
          message: `Inference complete: ${highCount} High, ${medCount} Medium, ${lowCount} Low Risk.`,
          type: "success",
        });
        setBackendOnline(true);
      } catch (err) {
        console.error("Prediction failed:", err);
        setPredictionStatus({
          message: `Prediction failed: ${err.message || "Could not connect to model backend"}`,
          type: "error",
        });
        setBackendOnline(false);
      } finally {
        setIsPredicting(false);
      }
    },
    []
  );

  const predictSingleArea = useCallback(
    async (area) => {
      await runPredictions([area]);
    },
    [runPredictions]
  );

  const mapOptions = useMemo(
    () => ({
      mapTypeControl: true,
      streetViewControl: true,
      fullscreenControl: true,
      zoomControl: true,
      clickableIcons: false,
    }),
    []
  );

  if (!apiKey) {
    return (
      <main className="setup-screen">
        <div className="setup-card">
          <h1>Google Maps API key missing</h1>
          <p>Add your key to <code>.env.local</code>:</p>
          <pre>NEXT_PUBLIC_GOOGLE_MAPS_API_KEY=YOUR_KEY_HERE</pre>
          <p>Then restart the Next.js development server.</p>
        </div>
      </main>
    );
  }

  return (
    <APIProvider apiKey={apiKey} libraries={["places"]}>
      <main className="app">
        <section className="map-section">
          <div className="map-search-panel">
            <PlaceSearch
              onPlaceSelect={({ name, center: placeCenter, viewport, placeId, areaSquareMeters }) => {
                const newId = crypto.randomUUID();
                const newArea = {
                  id: newId,
                  name,
                  date: selectedDate || todayString(),
                  center: placeCenter,
                  radiusMeters: null,
                  viewport,
                  areaSquareMeters,
                  placeId,
                };
                setAreas((prev) => [...prev, newArea]);
                setShowRadiusNotice(true);
              }}
            />
          </div>

          {showRadiusNotice && (
            <div className="radius-notice" role="status">
              <span>Adjust the selected area on the map to change its size.</span>
              <button
                type="button"
                className="radius-notice-dismiss"
                aria-label="Dismiss radius notice"
                onClick={() => setShowRadiusNotice(false)}
              >
                &times;
              </button>
            </div>
          )}

          {/* Floating Control Toolbar */}
          <div className="floating-menu">
            <button
              className={`menu-item ${mode !== "IDLE" ? "active" : ""}`}
              onClick={() => {
                if (mode === "IDLE") setMode("PLACING");
                else setMode("IDLE");
              }}
              title="Add Pin / Custom Area"
            >
              📍
            </button>
            <button
              className={`menu-item ${isPredicting ? "active" : ""}`}
              onClick={() => runPredictions(areas)}
              disabled={isPredicting || areas.length === 0}
              title="Run Flood Risk Prediction"
            >
              {isPredicting ? "⏳" : "✅"}
            </button>
            <button
              type="button"
              className={`menu-item delete-drag-handle ${isDraggingDelete ? "dragging" : ""}`}
              draggable={false}
              onMouseDown={(e) => {
                e.preventDefault();
                setIsDraggingDelete(true);
                setDragPos({ x: e.clientX, y: e.clientY });
              }}
              title="Drag to delete a pin"
            >
              🗑️
            </button>
          </div>

          {/* Map Risk Color Legend */}
          <div className="risk-legend">
            <span>
              <span className="legend-dot legend-high" /> High Risk (≥65%)
            </span>
            <span>
              <span className="legend-dot legend-medium" /> Med Risk (35-64%)
            </span>
            <span>
              <span className="legend-dot legend-low" /> Low Risk (&lt;35%)
            </span>
          </div>

          {isDraggingDelete && (
            <div
              className="dragging-delete-icon"
              style={{ left: dragPos.x, top: dragPos.y }}
            >
              🗑️
            </div>
          )}

          <Map
            className="map"
            mapId={mapId}
            defaultCenter={INDIA_CENTER}
            defaultZoom={5}
            gestureHandling={mode === "DRAWING" ? "none" : "auto"}
            {...mapOptions}
          >
            {boundariesEnabled && (
              <SelectedBoundary placeIds={boundaryPlaceIds} mapId={mapId} />
            )}
            <DragDropManager
              isDraggingDelete={isDraggingDelete}
              setIsDraggingDelete={setIsDraggingDelete}
              areas={areas}
              deleteArea={deleteArea}
            />
            <MapEvents
              mode={mode}
              center={center}
              setCenter={setCenter}
              setLiveRadius={setLiveRadius}
              setMode={setMode}
              selectedDate={selectedDate}
              setAreas={setAreas}
              selectedAreaId={selectedAreaId}
              setSelectedAreaId={setSelectedAreaId}
              areas={areas}
            />
            {center && (
              <>
                <Marker position={center} />
                {liveRadius > 0 && (
                  <Circle
                    center={center}
                    radius={liveRadius}
                    strokeColor="#3b82f6"
                    strokeOpacity={0.95}
                    strokeWeight={2}
                    fillColor="#3b82f6"
                    fillOpacity={0.16}
                    clickable={false}
                  />
                )}
              </>
            )}
            {areas.map((area, index) => {
              const isEditing = mode === "EDITING" && selectedAreaId === area.id;
              const displayRadius = isEditing && liveRadius > 0 ? liveRadius : area.radiusMeters;
              const isPickingSize = isEditing && liveRadius > 0;

              return (
                <React.Fragment key={area.id}>
                  <Marker
                    position={area.center}
                    title={`${area.name || `Pin ${index + 1}`} - ${area.prediction ? area.prediction.risk_percentage : "Uncalculated"}`}
                    draggable={isEditing}
                    onDragEnd={(e) => {
                      const newPos = e.latLng;
                      if (newPos) {
                        updateArea(area.id, {
                          center: { lat: newPos.lat(), lng: newPos.lng() },
                        });
                      }
                    }}
                    onClick={() => {
                      setInfoWindowArea(area);
                      setSelectedAreaId(area.id);
                    }}
                  />
                  {displayRadius != null && displayRadius > 0 && (
                    <Circle
                      center={area.center}
                      radius={displayRadius}
                      strokeColor={isPickingSize ? "#3b82f6" : "#b91c1c"}
                      strokeOpacity={0.9}
                      strokeWeight={isPickingSize ? 3 : 2}
                      fillColor={isPickingSize ? "#3b82f6" : "#ef4444"}
                      fillOpacity={0.16}
                      clickable={false}
                    />
                  )}
                </React.Fragment>
              );
            })}

            {/* Marker InfoWindow Details */}
            {infoWindowArea && (
              <InfoWindow
                position={infoWindowArea.center}
                onCloseClick={() => setInfoWindowArea(null)}
              >
                <div className="info-window-card">
                  <h3>{infoWindowArea.name || "Selected Location"}</h3>
                  <div className="info-window-badge-row">
                    <span style={{ fontSize: "11px", color: "#64748b" }}>
                      📅 {infoWindowArea.date}
                    </span>
                    {infoWindowArea.prediction ? (
                      <span className={`risk-badge ${getRiskVisuals(infoWindowArea.prediction.risk_level).badgeClass}`}>
                        {infoWindowArea.prediction.risk_level} ({infoWindowArea.prediction.risk_percentage})
                      </span>
                    ) : (
                      <span className="risk-badge" style={{ background: "#f1f5f9", color: "#475569" }}>
                        Pending
                      </span>
                    )}
                  </div>

                  {infoWindowArea.prediction?.features_extracted ? (
                    <div className="info-grid">
                      <div className="info-grid-item">
                        <span>🌧️ 24h Rain</span>
                        <strong>{infoWindowArea.prediction.features_extracted.rainfall_1d?.toFixed(1)} mm</strong>
                      </div>
                      <div className="info-grid-item">
                        <span>🌧️ 7d Rain Sum</span>
                        <strong>{infoWindowArea.prediction.features_extracted.rainfall_7d_sum?.toFixed(1)} mm</strong>
                      </div>
                      <div className="info-grid-item">
                        <span>🌊 Dist to River</span>
                        <strong>{infoWindowArea.prediction.features_extracted.dist_to_river_km?.toFixed(2)} km</strong>
                      </div>
                      <div className="info-grid-item">
                        <span>⛰️ Elevation</span>
                        <strong>{infoWindowArea.prediction.features_extracted.elevation?.toFixed(0)} m</strong>
                      </div>
                      <div className="info-grid-item">
                        <span>💧 API Index</span>
                        <strong>{infoWindowArea.prediction.features_extracted.api?.toFixed(1)}</strong>
                      </div>
                      <div className="info-grid-item">
                        <span>📐 Slope</span>
                        <strong>{infoWindowArea.prediction.features_extracted.slope?.toFixed(2)}°</strong>
                      </div>
                    </div>
                  ) : (
                    <p style={{ margin: "6px 0", fontSize: "12px", color: "#64748b" }}>
                      Run risk analysis to extract topographical and rainfall features.
                    </p>
                  )}

                  <button
                    type="button"
                    className="btn-predict-row"
                    style={{ width: "100%", marginTop: "4px" }}
                    onClick={() => predictSingleArea(infoWindowArea)}
                    disabled={isPredicting}
                  >
                    {isPredicting ? "Predicting..." : "⚡ Run Risk Analysis"}
                  </button>
                </div>
              </InfoWindow>
            )}
          </Map>
        </section>

        {/* Bottom Assessment Panel */}
        <section className="panel">
          <div className="panel-header-bar">
            <div className="panel-title-wrap">
              <h2>Disaster Risk Assessment</h2>
              <span className={`backend-badge ${backendOnline === true ? "online" : backendOnline === false ? "offline" : ""}`}>
                <span className="backend-dot" />
                {backendOnline === true ? "ML Model Online" : backendOnline === false ? "Backend Offline" : "Checking Model..."}
              </span>
            </div>
          </div>

          {/* Prediction Status / Progress Banner */}
          {predictionStatus && (
            <div className="prediction-status" style={{ margin: "0 20px 10px 20px" }}>
              <div className="prediction-status-icon">
                <span />
                <span />
                <span />
              </div>
              <div className="prediction-status-copy">
                <strong>Flood Risk Intelligence Engine</strong>
                <span>{predictionStatus.message}</span>
              </div>
            </div>
          )}

          {(mode === "DRAWING" || mode === "EDITING") && (
            <div className="creation-controls" style={{ padding: "0 20px" }}>
              <div className="live-stat">
                <span>Center</span>
                <strong>
                  {mode === "EDITING"
                    ? areas.find((a) => a.id === selectedAreaId)?.center
                      ? `${areas.find((a) => a.id === selectedAreaId).center.lat.toFixed(6)}, ${areas.find((a) => a.id === selectedAreaId).center.lng.toFixed(6)}`
                      : "Selecting..."
                    : center
                    ? `${center.lat.toFixed(6)}, ${center.lng.toFixed(6)}`
                    : "Selecting..."}
                </strong>
              </div>
              <div className="live-stat">
                <span>Area</span>
                <strong>
                  {formatArea(
                    mode === "EDITING" && liveRadius === 0
                      ? getAreaSquareMeters(areas.find((area) => area.id === selectedAreaId))
                      : areaFromRadius(liveRadius)
                  ).km || "0.000"}{" "}
                  km²
                </strong>
              </div>
            </div>
          )}

          {/* Collapsible Assessment Table */}
          <div className={`table-wrap ${isTableCollapsed ? "collapsed" : ""}`} style={{ margin: "0 20px 20px 20px" }}>
            <table>
              <thead onClick={() => setIsTableCollapsed(!isTableCollapsed)} style={{ cursor: "pointer" }}>
                <tr className="collapsible-header">
                  <th>Location / Pin</th>
                  <th>Date</th>
                  <th>Latitude</th>
                  <th>Longitude</th>
                  <th>Flood Risk Level</th>
                  <th>Rain (1d / 7d)</th>
                  <th>River Dist / Elevation</th>
                  <th>Area (km²)</th>
                  <th>Action</th>
                  <th className="collapse-indicator">{isTableCollapsed ? "▲ Expand" : "▼ Collapse"}</th>
                </tr>
              </thead>
              {!isTableCollapsed && (
                <tbody>
                  {areas.length === 0 ? (
                    <tr>
                      <td colSpan="10" className="empty">
                        No disaster areas created yet. Use the search bar or click 📍 to place pins on the map.
                      </td>
                    </tr>
                  ) : (
                    areas.map((area, index) => {
                      const pred = area.prediction;
                      const riskVisual = getRiskVisuals(pred?.risk_level);
                      const feats = pred?.features_extracted;

                      return (
                        <tr
                          key={area.id}
                          style={{
                            backgroundColor: selectedAreaId === area.id ? "#f0f9ff" : "transparent",
                            cursor: "default",
                          }}
                          onClick={() => {
                            setSelectedAreaId(area.id);
                            setInfoWindowArea(area);
                          }}
                        >
                          <td>
                            <input
                              type="text"
                              className="table-text-input"
                              value={area.name || `Pin ${index + 1}`}
                              onClick={(e) => e.stopPropagation()}
                              onChange={(e) => updateArea(area.id, { name: e.target.value })}
                            />
                          </td>
                          <td>
                            <input
                              type="date"
                              className="table-date-input"
                              value={area.date}
                              onClick={(e) => e.stopPropagation()}
                              onChange={(e) => updateArea(area.id, { date: e.target.value })}
                            />
                          </td>
                          <td>
                            <input
                              type="number"
                              className="table-num-input"
                              value={area.center?.lat?.toFixed(6) ?? ""}
                              onClick={(e) => e.stopPropagation()}
                              onChange={(e) => {
                                const val = parseFloat(e.target.value);
                                if (!isNaN(val)) {
                                  updateArea(area.id, { center: { ...area.center, lat: val } });
                                }
                              }}
                            />
                          </td>
                          <td>
                            <input
                              type="number"
                              className="table-num-input"
                              value={area.center?.lng?.toFixed(6) ?? ""}
                              onClick={(e) => e.stopPropagation()}
                              onChange={(e) => {
                                const val = parseFloat(e.target.value);
                                if (!isNaN(val)) {
                                  updateArea(area.id, { center: { ...area.center, lng: val } });
                                }
                              }}
                            />
                          </td>
                          <td style={{ padding: "8px 16px" }}>
                            {pred ? (
                              <span className={`risk-badge ${riskVisual.badgeClass}`}>
                                {pred.risk_level} ({pred.risk_percentage})
                              </span>
                            ) : (
                              <span style={{ color: "#94a3b8", fontSize: "12px" }}>Not run</span>
                            )}
                          </td>
                          <td style={{ padding: "8px 16px" }}>
                            {feats ? (
                              <span className="feature-pill">
                                {feats.rainfall_1d?.toFixed(1)} / {feats.rainfall_7d_sum?.toFixed(1)} mm
                              </span>
                            ) : (
                              <span style={{ color: "#94a3b8", fontSize: "12px" }}>—</span>
                            )}
                          </td>
                          <td style={{ padding: "8px 16px" }}>
                            {feats ? (
                              <span className="feature-pill">
                                {feats.dist_to_river_km?.toFixed(1)} km / {feats.elevation?.toFixed(0)} m
                              </span>
                            ) : (
                              <span style={{ color: "#94a3b8", fontSize: "12px" }}>—</span>
                            )}
                          </td>
                          <td style={{ padding: "8px 16px" }}>
                            {formatArea(getAreaSquareMeters(area)).km || "—"}
                          </td>
                          <td style={{ padding: "8px 16px" }} onClick={(e) => e.stopPropagation()}>
                            <button
                              type="button"
                              className="btn-predict-row"
                              onClick={() => predictSingleArea(area)}
                              disabled={isPredicting}
                            >
                              ⚡ Predict
                            </button>
                          </td>
                          <td onClick={(e) => e.stopPropagation()}>
                            <button
                              className="delete-btn"
                              onClick={() => deleteArea(area.id)}
                              title="Delete area"
                            >
                              🗑️
                            </button>
                          </td>
                        </tr>
                      );
                    })
                  )}
                </tbody>
              )}
            </table>
          </div>
        </section>
      </main>
    </APIProvider>
  );
}
