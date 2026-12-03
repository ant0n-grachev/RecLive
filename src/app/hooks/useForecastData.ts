import {useEffect, useRef, useState} from "react";
import {fetchForecastDays} from "../../lib/api/forecastParser";
import type {ForecastAccuracy} from "../../lib/api/schemas";
import type {FacilityId} from "../../lib/types/facility";
import type {ForecastDay} from "../../lib/types/forecast";
import type {OccupancyThresholds} from "../../shared/utils/styles";

export interface ForecastHourBounds {
    startHour: number | null;
    endHour: number | null;
}

interface LatestForecastSnapshot {
    facility: FacilityId | null;
    hasData: boolean;
}

interface UseForecastDataArgs {
    facility: FacilityId;
    refreshKey: number;
}

export interface ForecastDataState {
    accuracy: ForecastAccuracy | null;
    forecastDays: ForecastDay[];
    forecastOccupancyThresholds: OccupancyThresholds | null;
    forecastSectionOccupancyThresholds: Partial<Record<string, OccupancyThresholds>>;
    forecastLocationOccupancyThresholds: Partial<Record<number, OccupancyThresholds>>;
    forecastHourBounds: ForecastHourBounds;
    forecastError: string | null;
    isForecastLoading: boolean;
    hasPendingForecastRetry: boolean;
}

export const useForecastData = ({
    facility,
    refreshKey,
}: UseForecastDataArgs): ForecastDataState => {
    const [accuracy, setAccuracy] = useState<ForecastAccuracy | null>(null);
    const [forecastDays, setForecastDays] = useState<ForecastDay[]>([]);
    const [forecastDataFacility, setForecastDataFacility] = useState<FacilityId | null>(null);
    const [forecastOccupancyThresholds, setForecastOccupancyThresholds] = useState<OccupancyThresholds | null>(null);
    const [forecastSectionOccupancyThresholds, setForecastSectionOccupancyThresholds] = useState<Partial<Record<string, OccupancyThresholds>>>({});
    const [forecastLocationOccupancyThresholds, setForecastLocationOccupancyThresholds] = useState<Partial<Record<number, OccupancyThresholds>>>({});
    const [forecastHourBounds, setForecastHourBounds] = useState<ForecastHourBounds>({
        startHour: null,
        endHour: null,
    });
    const [forecastError, setForecastError] = useState<string | null>(null);
    const [isForecastLoading, setIsForecastLoading] = useState(false);
    const [hasPendingForecastRetry, setHasPendingForecastRetry] = useState(false);
    const latestForecastSnapshotRef = useRef<LatestForecastSnapshot>({
        facility: null,
        hasData: false,
    });

    useEffect(() => {
        latestForecastSnapshotRef.current = {
            facility: forecastDataFacility,
            hasData: forecastDays.length > 0,
        };
    }, [forecastDataFacility, forecastDays]);

    useEffect(() => {
        const controller = new AbortController();
        let isCancelled = false;
        const latestForecastSnapshot = latestForecastSnapshotRef.current;
        const hasForecastForCurrentFacility = (
            latestForecastSnapshot.facility === facility
            && latestForecastSnapshot.hasData
        );

        const loadForecast = async () => {
            setIsForecastLoading(true);
            setForecastError(null);
            if (!hasForecastForCurrentFacility) {
                setHasPendingForecastRetry(false);
                setForecastDataFacility(null);
                setForecastDays([]);
                setForecastOccupancyThresholds(null);
                setForecastSectionOccupancyThresholds({});
                setForecastLocationOccupancyThresholds({});
                setForecastHourBounds({startHour: null, endHour: null});
            }

            try {
                const forecastPayload = await fetchForecastDays(facility, controller.signal);
                if (isCancelled || controller.signal.aborted) return;
                setForecastDataFacility(facility);
                setHasPendingForecastRetry(false);
                setAccuracy(forecastPayload.accuracy);
                setForecastDays(forecastPayload.days);
                setForecastOccupancyThresholds(forecastPayload.occupancyThresholds);
                setForecastSectionOccupancyThresholds(forecastPayload.sectionOccupancyThresholds);
                setForecastLocationOccupancyThresholds(forecastPayload.locationOccupancyThresholds);
                setForecastHourBounds({
                    startHour: forecastPayload.forecastDayStartHour,
                    endHour: forecastPayload.forecastDayEndHour,
                });
            } catch {
                if (isCancelled || controller.signal.aborted) return;
                if (hasForecastForCurrentFacility) {
                    setHasPendingForecastRetry(true);
                    setForecastError(null);
                    return;
                }
                setForecastDataFacility(null);
                setForecastDays([]);
                setForecastOccupancyThresholds(null);
                setForecastSectionOccupancyThresholds({});
                setForecastLocationOccupancyThresholds({});
                setForecastError("Forecast unavailable right now.");
                setForecastHourBounds({startHour: null, endHour: null});
            } finally {
                if (!isCancelled && !controller.signal.aborted) {
                    setIsForecastLoading(false);
                }
            }
        };

        void loadForecast();

        return () => {
            isCancelled = true;
            controller.abort();
        };
    }, [facility, refreshKey]);

    return {
        accuracy: forecastDataFacility === facility ? accuracy : null,
        forecastDays,
        forecastOccupancyThresholds,
        forecastSectionOccupancyThresholds,
        forecastLocationOccupancyThresholds,
        forecastHourBounds,
        forecastError,
        isForecastLoading,
        hasPendingForecastRetry,
    };
};
